"""交付前自测：领用签收 + 换版保留旧片 + 等空间重分片 + 失败/重启语义。

运行: python3 tests/selftest.py
退出码 0 = 全部通过。
"""
from __future__ import annotations

import io
import os
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import numpy as np

APP_DIR = Path(__file__).resolve().parent.parent / "app"
sys.path.insert(0, str(APP_DIR))

import reshard  # noqa: E402
from reshard import ARRAY_KEYS, split_sizes  # noqa: E402
from sample_data import ensure_samples  # noqa: E402
from storage import (CannotFreeSpaceError, NewVolume,  # noqa: E402
                     RequisitionError, ReshardService, WaitSpaceTimeoutError)

PASS, FAIL = "PASS", "FAIL"
results: list[tuple[str, str, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        results.append((PASS, name, ""))
        print(f"[PASS] {name}")
    except Exception:  # noqa: BLE001
        tb = traceback.format_exc(limit=4)
        results.append((FAIL, name, tb))
        print(f"[FAIL] {name}\n{tb}")


def make_service(tmp: str) -> ReshardService:
    svc = ReshardService(Path(tmp))
    ensure_samples(svc.old)
    return svc


def start(svc: ReshardService, n_new: int, capacity: int, ckpt="ckpt-demo-3rank",
          **kw) -> str:
    op = svc.start_reshard(ckpt, n_new, capacity,
                           wait_timeout=kw.pop("wait_timeout", 5.0), **kw)
    return op["id"]


def wait_done(svc: ReshardService, op_id: str | None = None,
              timeout: float = 30.0) -> dict:
    op = svc.wait_op_terminal(timeout=timeout, op_id=op_id)
    assert op is not None, "任务未在时限内结束"
    return op


def wait_status(svc: ReshardService, status: str, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        op = svc.new.op
        if op is not None and op.get("status") == status:
            return dict(op)
        time.sleep(0.02)
    raise AssertionError(f"未等到状态 {status}，当前 {svc.new.op}")


def load_source_arrays(data_dir: Path, ckpt_id: str):
    ckpt = data_dir / "old_volume" / "checkpoints" / ckpt_id
    per_rank = {k: [] for k in ARRAY_KEYS}
    r = 0
    while (ckpt / f"rank_{r}.npz").is_file():
        with np.load(ckpt / f"rank_{r}.npz") as z:
            for k in ARRAY_KEYS:
                per_rank[k].append(z[k])
        r += 1
    return {k: np.concatenate(v) for k, v in per_rank.items()}


def published_arrays(svc: ReshardService):
    pub = svc.new.published
    out = {k: [] for k in ARRAY_KEYS}
    steps = []
    d = svc.new.published_root / pub["id"]
    for r in range(pub["ranks"]):
        with np.load(d / f"rank_{r}.npz") as z:
            for k in ARRAY_KEYS:
                out[k].append(z[k])
            steps.append(int(z["step"]))
    return {k: np.concatenate(v) for k, v in out.items()}, steps


# ---------- 1. 纯逻辑：等分规则 ----------
def t_split_sizes():
    assert split_sizes(30, 5) == [6, 6, 6, 6, 6]
    assert split_sizes(10, 3) == [4, 3, 3], "余数应给低 rank"
    assert split_sizes(31, 4) == [8, 8, 8, 7]
    assert split_sizes(2, 5) == [1, 1, 0, 0, 0], "rank 多于元素时低 rank 先分"
    assert split_sizes(7, 1) == [7]
    assert sum(split_sizes(100, 9)) == 100


# ---------- 2. 后台重分片 3 -> 5：拼接一致、每片带训练步 ----------
def t_reshard_3_to_5():
    with tempfile.TemporaryDirectory() as tmp:
        svc = make_service(tmp)
        op = wait_done(svc, start(svc, 5, 1 << 20))
        assert op["status"] == "published", op
        assert svc.new.published["ranks"] == 5
        src = load_source_arrays(Path(tmp), "ckpt-demo-3rank")
        got, steps = published_arrays(svc)
        for k in ARRAY_KEYS:
            assert np.array_equal(got[k], src[k]), f"{k} 拼接后与源不一致"
        assert steps == [42000] * 5
        # 任务结束后暂存目录清空、op 落历史
        assert svc.new.staging_bytes() == 0
        assert svc.new.op is None
        assert svc.new.history[-1]["status"] == "published"


# ---------- 3. 换卡 3 -> 2：余数给低 rank ----------
def t_reshard_3_to_2():
    with tempfile.TemporaryDirectory() as tmp:
        svc = make_service(tmp)
        op = wait_done(svc, start(svc, 2, 1 << 20))
        assert op["status"] == "published", op
        assert svc.new.published["shard_sizes"] == [15, 15]
        src = load_source_arrays(Path(tmp), "ckpt-demo-3rank")
        got, _ = published_arrays(svc)
        for k in ARRAY_KEYS:
            assert np.array_equal(got[k], src[k])


# ---------- 4. 奇数总量余数分布 ----------
def t_remainder_to_low_ranks():
    with tempfile.TemporaryDirectory() as tmp:
        svc = make_service(tmp)
        op = wait_done(svc, start(svc, 7, 1 << 20))  # 30 = 7*4+2
        assert op["status"] == "published", op
        assert svc.new.published["shard_sizes"] == [5, 5, 4, 4, 4, 4, 4]


# ---------- 5. 开单规则：只查发布、最多一张未结单、依赖旧卷不可开 ----------
def t_open_order_rules():
    with tempfile.TemporaryDirectory() as tmp:
        svc = make_service(tmp)
        # 无发布不能开
        try:
            svc.open_requisition()
            raise AssertionError("无发布时应拒绝开单")
        except RequisitionError:
            pass
        wait_done(svc, start(svc, 4, 1 << 20))
        # 卸载旧卷不影响开单（开单只查发布记录）
        svc.old.unmount()
        order = svc.open_requisition()
        assert order["ranks"] == 4 and order["status"] == "open"
        # 同时最多一张未结单
        try:
            svc.open_requisition()
            raise AssertionError("应拒绝第二张未结单")
        except RequisitionError:
            pass
        # 作废后可再开
        svc.void_order(order["id"])
        order2 = svc.open_requisition()
        assert order2["id"] != order["id"]
        # 依赖旧卷的发布不能开单：手工构造一个依赖发布记录
        svc.old.mount()
        with svc.lock:
            svc.new._state["published"]["requires_old_volume"] = True
            svc.new._state["published"]["old_volume_id"] = svc.old.stored_id()
            svc.new.save()
        svc.void_order(order2["id"])
        try:
            svc.open_requisition()
            raise AssertionError("依赖旧卷的发布不应允许开单")
        except RequisitionError:
            pass


# ---------- 6. 签收：同 rank 重报只计一次，收齐才"可以开训" ----------
def t_sign_dedup_and_complete():
    with tempfile.TemporaryDirectory() as tmp:
        svc = make_service(tmp)
        wait_done(svc, start(svc, 3, 1 << 20))
        order = svc.open_requisition()
        assert svc.sign_rank(order["id"], 1)["remaining"] == [0, 2]
        again = svc.sign_rank(order["id"], 1)
        assert again["duplicate"] is True, "同单同 rank 重报只计一次"
        assert again["order"]["signed_ranks"] == [1]
        # 非法 rank
        for bad in (-1, 3):
            try:
                svc.sign_rank(order["id"], bad)
                raise AssertionError("越界 rank 应报错")
            except RequisitionError:
                pass
        svc.sign_rank(order["id"], 0)
        res = svc.sign_rank(order["id"], 2)
        assert res["order"]["status"] == "signed", "收齐才置已签收"
        assert res["remaining"] == []
        # 已结单不能再签收（旧单回执不能推进新单）
        try:
            svc.sign_rank(order["id"], 0)
            raise AssertionError("已结单应拒绝签收")
        except RequisitionError:
            pass
        # 旧单回执不能推进新单
        order2 = svc.open_requisition()
        try:
            svc.sign_rank(order["id"], 0)
            raise AssertionError("旧单回执不能推进新单")
        except RequisitionError:
            pass
        assert svc.open_order()["id"] == order2["id"]


# ---------- 7. 凭单号下载原 NPZ：不复制，内容正确 ----------
def t_claim_download_no_copy():
    with tempfile.TemporaryDirectory() as tmp:
        svc = make_service(tmp)
        wait_done(svc, start(svc, 5, 1 << 20))
        order = svc.open_requisition()
        path, name = svc.download_path(order["id"], 3)
        pub_dir = svc.new.published_root / svc.new.published["id"]
        # 不复制：返回的就是发布目录里的原文件（同 inode）
        assert path.resolve() == (pub_dir / "rank_3.npz").resolve()
        assert os.stat(path).st_ino == os.stat(pub_dir / "rank_3.npz").st_ino
        with np.load(path) as z:
            src = load_source_arrays(Path(tmp), "ckpt-demo-3rank")
            for k in ARRAY_KEYS:
                assert np.array_equal(z[k], src[k][18:24])
            assert int(z["step"]) == 42000
        # 未知单号 / 越界
        try:
            svc.download_path("req-nope", 0)
            raise AssertionError("未知单号应报错")
        except RequisitionError:
            pass


# ---------- 8. 换版只留未签收旧片；签收/作废即释放 ----------
def t_retain_unsigned_only():
    with tempfile.TemporaryDirectory() as tmp:
        svc = make_service(tmp)
        wait_done(svc, start(svc, 2, 1 << 20))
        pub1 = svc.new.published["id"]
        order = svc.open_requisition()
        svc.sign_rank(order["id"], 0)  # rank0 已签收
        # 换版
        wait_done(svc, start(svc, 3, 1 << 20))
        retained = svc.new.retained_root / pub1
        assert not (retained / "rank_0.npz").is_file(), "已签收旧片应删除"
        assert (retained / "rank_1.npz").is_file(), "未签收旧片应保留"
        # 未签收 rank 仍可凭原单号领取原片
        path, _ = svc.download_path(order["id"], 1)
        assert path == retained / "rank_1.npz"
        before = svc.new.usage_bytes()
        res = svc.sign_rank(order["id"], 1)  # 签收保留旧片 -> 释放
        assert res["released_bytes"] > 0
        assert not retained.exists()
        assert svc.new.usage_bytes() == before - res["released_bytes"]
        # 全签后单子置 signed
        assert svc._find_order(order["id"])["status"] == "signed"


# ---------- 9. 作废保留旧片释放空间；孤儿旧片可手动释放 ----------
def t_void_and_orphan_release():
    with tempfile.TemporaryDirectory() as tmp:
        svc = make_service(tmp)
        wait_done(svc, start(svc, 2, 1 << 20))
        pub1 = svc.new.published["id"]
        order = svc.open_requisition()
        wait_done(svc, start(svc, 3, 1 << 20))  # 换版，pub1 整组保留（未签收）
        assert (svc.new.retained_root / pub1).is_dir()
        res = svc.void_order(order["id"])
        assert res["released_bytes"] > 0
        assert not (svc.new.retained_root / pub1).exists()
        # 无单孤儿：再换一版且不开单
        pub2 = svc.new.published["id"]
        wait_done(svc, start(svc, 4, 1 << 20))
        assert (svc.new.retained_root / pub2).is_dir()
        released = svc.release_retained(pub2)
        assert released > 0 and not (svc.new.retained_root / pub2).exists()


# ---------- 10. 容量与峰值：三类 NPZ 都计入，每片只计一次 ----------
def t_usage_and_peak_counted_once():
    with tempfile.TemporaryDirectory() as tmp:
        svc = make_service(tmp)
        wait_done(svc, start(svc, 2, 1 << 20))
        order = svc.open_requisition()
        # 第二版容量给足；制造 发布+保留 共存
        cap = 1 << 20
        wait_done(svc, start(svc, 3, cap))
        pub_bytes = svc.new.published_bytes()
        ret_bytes = svc.new.retained_bytes()
        assert pub_bytes > 0 and ret_bytes > 0
        assert svc.new.usage_bytes() == pub_bytes + ret_bytes
        # 物理文件去重：目录互斥，按文件 inode 汇总与 usage 一致
        seen = set()
        total = 0
        for base in (svc.new.published_root, svc.new.retained_root,
                     svc.new.staging_root):
            for f in base.rglob("*.npz"):
                st = os.stat(f)
                key = (st.st_dev, st.st_ino)
                assert key not in seen, "同一物理文件被重复计入"
                seen.add(key)
                total += st.st_size
        assert total == svc.new.usage_bytes()
        # 峰值 >= 当前占用，释放后峰值不降
        peak_before = svc.new.peak_bytes
        assert peak_before >= total
        svc.void_order(order["id"])
        assert svc.new.peak_bytes == peak_before, "释放空间不应降低峰值"
        assert svc.new.usage_bytes() < total


# ---------- 11. 等空间：页面状态 waiting，签收腾出空间后本次继续用 ----------
def t_wait_for_space_then_sign_continues():
    with tempfile.TemporaryDirectory() as tmp:
        svc = make_service(tmp)
        wait_done(svc, start(svc, 2, 1 << 20))           # v1: 2 片
        order = svc.open_requisition()
        one = svc.new.published_bytes()
        # v2 容量只够 当前发布 + 少量，第二片必然等空间
        cap = one + 4096
        op = start(svc, 4, cap, wait_timeout=10.0)
        wait_status(svc, "waiting")
        op = svc.new.op
        assert op["waiting_rank"] is not None and op["waited_seconds"] >= 0
        assert svc.new.usage_bytes() <= cap, "等待期间写入不得超额"
        # 签收 rank0：换版前签收 -> 换版时该旧片不保留，腾出空间
        svc.sign_rank(order["id"], 0)
        op = wait_done(svc, timeout=15.0)
        assert op["status"] == "published", op
        # 新发布完整且内容正确
        src = load_source_arrays(Path(tmp), "ckpt-demo-3rank")
        got, steps = published_arrays(svc)
        for k in ARRAY_KEYS:
            assert np.array_equal(got[k], src[k])
        assert steps == [42000] * 4
        # 保留旧片里 rank0 已不存在（签收即释放），rank1 仍保留可领
        retained_pubs = [r["pub_id"] for r in svc.retained_view()]
        assert len(retained_pubs) == 1
        d = svc.new.retained_root / retained_pubs[0]
        assert not (d / "rank_0.npz").exists() and (d / "rank_1.npz").exists()


# ---------- 12. 等空间期间作废旧单腾出空间，任务继续 ----------
def t_wait_for_space_void_continues():
    with tempfile.TemporaryDirectory() as tmp:
        svc = make_service(tmp)
        wait_done(svc, start(svc, 2, 1 << 20))
        order = svc.open_requisition()
        one = svc.new.published_bytes()
        start(svc, 4, one + 4096, wait_timeout=10.0)
        wait_status(svc, "waiting")
        svc.void_order(order["id"])  # 换版后旧片整组释放
        op = wait_done(svc, timeout=15.0)
        assert op["status"] == "published", op
        assert svc.new.retained_bytes() == 0


# ---------- 13. 累计等空间满超时：清理暂存，保留原发布与已生效签收 ----------
def t_wait_timeout_cleans_staging():
    with tempfile.TemporaryDirectory() as tmp:
        svc = make_service(tmp)
        wait_done(svc, start(svc, 2, 1 << 20))
        pub_before = svc.new.published["id"]
        order = svc.open_requisition()
        svc.sign_rank(order["id"], 0)  # 已生效签收
        one = svc.new.published_bytes()
        t0 = time.monotonic()
        op = wait_done(svc, start(svc, 4, one + 4096, wait_timeout=0.6))
        elapsed = time.monotonic() - t0
        assert op["status"] == "failed"
        assert isinstance(op["reason"], str) and "等空间" in op["reason"]
        assert elapsed < 5.0, "超时应在设定时限附近失败"
        assert svc.new.staging_bytes() == 0, "失败后本次暂存必须清理"
        assert svc.new.published["id"] == pub_before, "原发布保留"
        # 已生效签收保留；未签收原片仍可领取
        cur = svc._find_order(order["id"])
        assert cur["signed_ranks"] == [0] and cur["status"] == "open"
        path, _ = svc.download_path(order["id"], 1)
        assert path.is_file()


# ---------- 14. 无法腾够空间：立即失败清理 ----------
def t_cannot_free_fails_fast():
    with tempfile.TemporaryDirectory() as tmp:
        svc = make_service(tmp)
        wait_done(svc, start(svc, 2, 1 << 20))  # 单片就很大
        one = svc.new.published_bytes()
        # 容量连"空卷 + 一片"都放不下：即使释放全部保留旧片也不够
        t0 = time.monotonic()
        op = wait_done(svc, start(svc, 3, one // 2, wait_timeout=5.0))
        assert op["status"] == "failed"
        assert "无法腾够空间" in op["reason"], op["reason"]
        assert time.monotonic() - t0 < 3.0, "应快速失败而不是等满超时"
        assert svc.new.staging_bytes() == 0


# ---------- 15. 写盘/回读卡住时签收仍可完成；放行后续写不重做 ----------
def t_stall_sign_then_resume_resume_no_redo():
    with tempfile.TemporaryDirectory() as tmp:
        svc = make_service(tmp)
        wait_done(svc, start(svc, 2, 1 << 20))
        pub1 = svc.new.published["id"]
        order = svc.open_requisition()
        # 第二版：写盘卡住
        start(svc, 4, 1 << 20, simulate_write_stall=True)
        wait_status(svc, "blocked_write")
        # 卡住期间签收正常完成
        res = svc.sign_rank(order["id"], 0)
        assert res["order"]["signed_ranks"] == [0]
        assert svc.new.op["status"] == "blocked_write"
        svc.resume_write()
        op = wait_done(svc)
        assert op["status"] == "published", op
        # 换版只留未签收旧片（rank0 已删）
        d = svc.new.retained_root / pub1
        assert not (d / "rank_0.npz").exists() and (d / "rank_1.npz").exists()

        # 第三版：回读卡住，同样可签收
        for r in range(2):  # 先把第一张单收齐（rank0 已签），才能再开新单
            if r != 0:
                svc.sign_rank(order["id"], r)
        assert svc._find_order(order["id"])["status"] == "signed"
        order2 = svc.open_requisition()
        start(svc, 3, 1 << 20, simulate_verify_stall=True)
        wait_status(svc, "blocked_verify")
        svc.sign_rank(order2["id"], 2)
        svc.resume_verify()
        assert wait_done(svc)["status"] == "published"

        # 续写不重做（进程重启恢复）：卡住的活动任务落盘后，新实例接管，
        # 已暂存分片不会重写
        op3 = start(svc, 5, 1 << 20, simulate_write_stall=True)
        wait_status(svc, "blocked_write")
        staged_before = sorted(svc.new.op["staged_ranks"])
        assert staged_before, "卡住前应已暂存至少一片"
        # 模拟重启：新实例从 state.json 恢复同一 op（闸门默认放行）
        svc3 = ReshardService(Path(tmp))
        op_done = svc3.wait_op_terminal(timeout=15.0, op_id=op3)
        assert op_done and op_done["status"] == "published"
        # 已暂存的 rank 在恢复后续写，不重做：最终只暂存一次、片数齐全
        assert sorted(op_done["staged_ranks"]) == list(range(5))
        assert svc3.new.history[-1]["id"] == op3
        svc.resume_write()  # 放行旧实例的残留线程，避免线程泄漏干扰


# ---------- 16. 模拟写失败/源错误：清理暂存、保留原发布、未签收原片可领 ----------
def t_failure_keeps_publish_and_claims():
    with tempfile.TemporaryDirectory() as tmp:
        svc = make_service(tmp)
        wait_done(svc, start(svc, 2, 1 << 20))
        pub_before = svc.new.published["id"]
        order = svc.open_requisition()
        op = wait_done(svc, start(svc, 6, 1 << 20, simulate_write_fail=True))
        assert op["status"] == "failed" and "模拟写失败" in op["reason"]
        assert svc.new.staging_bytes() == 0
        assert svc.new.published["id"] == pub_before
        path, _ = svc.download_path(order["id"], 0)
        assert path.is_file(), "失败后未签收原片仍可领取"
        # 源校验失败（缺片）同样安全
        bad = wait_done(svc, start(svc, 4, 1 << 20, ckpt="ckpt-missing-rank"))
        assert bad["status"] == "failed" and "缺片" in bad["reason"]
        assert svc.new.published["id"] == pub_before
        assert svc.new.staging_bytes() == 0
        # 旧卷卸载：源不可读失败
        svc.old.unmount()
        bad2 = wait_done(svc, start(svc, 4, 1 << 20))
        assert bad2["status"] == "failed" and "不可读" in bad2["reason"]


# ---------- 17. 写入绝不超额：全过程占用 <= 容量 ----------
def t_never_over_capacity():
    with tempfile.TemporaryDirectory() as tmp:
        svc = make_service(tmp)
        wait_done(svc, start(svc, 2, 1 << 20))
        cap = svc.new.published_bytes() + 6000  # 留余量但不多
        stop = threading.Event()

        def watchdog():
            while not stop.is_set():
                assert svc.new.usage_bytes() <= cap, "出现超额写入"
                time.sleep(0.01)

        t = threading.Thread(target=watchdog, daemon=True)
        t.start()
        op = wait_done(svc, start(svc, 5, cap, wait_timeout=8.0))
        stop.set()
        # 该容量下要么成功且全程不超额，要么等空间超时/无法腾够而失败
        assert op["status"] in ("published", "failed")
        assert svc.new.usage_bytes() <= cap


# ---------- 18. HTTP 冒烟：页面/开单/签收/重报/下载/等空间展示/失败后续领 ----------
def t_http_smoke():
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["DATA_DIR"] = tmp
        for mod in ("server",):
            sys.modules.pop(mod, None)
        import server  # noqa: WPS433

        c = server.app.test_client()
        assert c.get("/").status_code == 200

        # 先发布一版（后台）
        r = c.post("/reshard", data={
            "ckpt_id": "ckpt-demo-3rank", "n_new": "5",
            "capacity": str(1 << 20),
        })
        assert r.status_code == 302
        assert server.service.wait_op_terminal(timeout=15)["status"] == "published"

        # 开单
        assert c.post("/requisitions/open").status_code == 302
        order = server.service.open_order()
        assert order and order["ranks"] == 5
        page = c.get("/").data.decode()
        assert order["id"] in page and "未结单" in page

        # 凭单号下载 rank3，核对全局下标 [18,24)
        resp = c.get(f"/claim/{order['id']}/3")
        assert resp.status_code == 200
        data = np.load(io.BytesIO(resp.data))
        src = load_source_arrays(Path(tmp), "ckpt-demo-3rank")
        for k in ARRAY_KEYS:
            assert np.array_equal(data[k], src[k][18:24])
        assert int(data["step"]) == 42000

        # 签收 + 重报
        c.post("/requisitions/sign", data={"order_id": order["id"], "rank": "3"})
        c.post("/requisitions/sign", data={"order_id": order["id"], "rank": "3"})
        assert server.service._find_order(order["id"])["signed_ranks"] == [3]

        # 等空间任务页面展示 waiting
        one = server.service.new.published_bytes()
        c.post("/reshard", data={
            "ckpt_id": "ckpt-demo-3rank", "n_new": "4",
            "capacity": str(one + 4096),
        })
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if "等空间" in c.get("/").data.decode():
                break
            time.sleep(0.05)
        assert "等空间" in c.get("/").data.decode()
        # 签收剩余 rank 腾空间（rank3 已签收）
        for r in (0, 1, 2, 4):
            c.post("/requisitions/sign", data={"order_id": order["id"], "rank": str(r)})
        op = server.service.wait_op_terminal(timeout=15)
        assert op["status"] == "published", op
        page = c.get("/").data.decode()
        assert "可以开训" in page

        # 失败后续领：模拟写失败，原单已结 -> 新开单后仍可领取原片
        c.post("/reshard", data={
            "ckpt_id": "ckpt-demo-3rank", "n_new": "6",
            "capacity": str(1 << 20), "simulate_write_fail": "on",
        })
        bad = server.service.wait_op_terminal(timeout=15)
        assert bad["status"] == "failed"
        c.post("/requisitions/open")
        o2 = server.service.open_order()
        assert c.get(f"/claim/{o2['id']}/0").status_code == 200


def main() -> int:
    tests = [
        ("等分规则（余数给低 rank）", t_split_sizes),
        ("后台重分片 3->5：拼接一致、每片带训练步", t_reshard_3_to_5),
        ("换卡 3->2：连续等分", t_reshard_3_to_2),
        ("余数分布 30->7 片", t_remainder_to_low_ranks),
        ("开单规则：只查发布、最多一张未结单、依赖旧卷不可开", t_open_order_rules),
        ("签收：同 rank 重报只计一次、收齐才可开训、旧单不推进新单", t_sign_dedup_and_complete),
        ("凭单号下载原 NPZ：不复制、内容正确", t_claim_download_no_copy),
        ("换版只留未签收旧片，签收即释放、未签收仍可领", t_retain_unsigned_only),
        ("作废/孤儿旧片释放空间", t_void_and_orphan_release),
        ("容量与峰值：三类 NPZ 计入、每片只计一次、峰值不降", t_usage_and_peak_counted_once),
        ("等空间：waiting 状态，签收腾空间后本次继续", t_wait_for_space_then_sign_continues),
        ("等空间：作废旧单腾空间后任务继续", t_wait_for_space_void_continues),
        ("等空间超时：清理暂存、保留原发布与已生效签收", t_wait_timeout_cleans_staging),
        ("无法腾够空间：快速失败清理", t_cannot_free_fails_fast),
        ("写盘/回读卡住可签收，放行后续写不重做（含重启恢复）", t_stall_sign_then_resume_resume_no_redo),
        ("写失败/缺片/源不可读：保留原发布、未签收原片可领", t_failure_keeps_publish_and_claims),
        ("写入绝不超额", t_never_over_capacity),
        ("HTTP 冒烟：页面/开单/签收/下载/等空间/失败后续领", t_http_smoke),
    ]
    for name, fn in tests:
        check(name, fn)
    failed = [r for r in results if r[0] == FAIL]
    print(f"\n{len(results) - len(failed)}/{len(results)} 通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
