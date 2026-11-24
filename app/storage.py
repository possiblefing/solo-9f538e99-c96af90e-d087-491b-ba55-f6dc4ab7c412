"""卷模拟、领用单与换版重分片流程。

目录（均在 DATA_DIR/new_volume 下）：
  published/<pub_id>/rank_r.npz   当前发布（每个 pub 只有一套，物理文件不复制）
  retained/<pub_id>/rank_r.npz    换版后保留的旧片（仅未签收 rank 的文件）
  staging/<op_id>/rank_r.npz      本次重分片已暂存的分片（可续写，不重做）

容量与峰值：当前发布 + 暂存 + 保留旧片的 NPZ 字节都计入，每个物理文件只计一次；
峰值是分片文件总字节的历史最高水位，释放空间不会降低峰值。

领用单（requisition）：
  - 只针对当前发布、且发布不依赖旧卷时才能开单；全局同时最多一张未结单。
  - rank 凭单号下载原 NPZ 并签收；同单同 rank 重报只计一次；旧单回执不能推进新单。
  - 收齐全部 rank 才置为已签收（页面据此显示"可以开训"）；未结单可作废。
  - 换版后未结单仍然有效：其指向的发布变为 retained，签收/作废即删除对应旧片释放空间。

重分片（后台线程 + 条件变量）：
  - 先在内存序列化每片拿到精确字节，容量够才落盘，写入绝不超额。
  - 下一片放不下但释放保留旧片后够用 -> 状态"等空间"，等待签收/作废腾空间，
    腾出的空间供本次继续用；累计等空间满 wait_timeout（默认 30s）-> 失败清理。
  - 即使释放全部保留旧片也不够 -> 立即失败；重分片本身出错同样清理本次暂存，
    保留原发布与已生效签收，未签收原片仍可领取。
  - 已暂存分片在状态文件里登记，重启/换版后续写不重做。
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

from reshard import (ARRAY_KEYS, CannotFreeSpaceError, ReshardError,
                     SimulatedWriteError, SourceUnreadableError,
                     WaitSpaceTimeoutError, load_source_checkpoint,
                     reshard_arrays, serialize_shard, split_sizes,
                     verify_shards, write_shard_bytes)

ACTIVE_STATUSES = ("starting", "running", "waiting", "blocked_write",
                   "blocked_verify", "verifying")
TERMINAL_STATUSES = ("published", "failed")
DEFAULT_WAIT_TIMEOUT = float(os.environ.get("RESHARD_WAIT_TIMEOUT", "30"))


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _npz_bytes(path: Path) -> int:
    """只统计 NPZ 字节：清单/状态文件不计入容量。"""
    path = Path(path)
    if not path.is_dir():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*.npz") if p.is_file())


class RequisitionError(ReshardError):
    """领用单操作不合法（消息面向用户）。"""


class OldVolume:
    """旧卷：mount.json 记录挂载状态；挂载的卷 id 与盘上 id 一致才可读。"""

    def __init__(self, root: Path):
        self.dir = Path(root) / "old_volume"
        self.mount_file = Path(root) / "mount.json"

    # ---- 挂载状态 ----
    def _read_mount(self) -> dict:
        if self.mount_file.is_file():
            try:
                return json.loads(self.mount_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
        return {"mounted": False, "volume_id": None}

    def _write_mount(self, mounted: bool, volume_id: str | None) -> None:
        self.mount_file.parent.mkdir(parents=True, exist_ok=True)
        self.mount_file.write_text(
            json.dumps({"mounted": mounted, "volume_id": volume_id}, indent=2),
            encoding="utf-8",
        )

    def stored_id(self) -> str | None:
        f = self.dir / "volume.id"
        return f.read_text(encoding="utf-8").strip() if f.is_file() else None

    def status(self) -> dict:
        m = self._read_mount()
        sid = self.stored_id()
        return {
            "mounted": bool(m.get("mounted")),
            "volume_id": m.get("volume_id"),
            "stored_id": sid,
            "accessible": bool(m.get("mounted")) and m.get("volume_id") == sid,
        }

    def accessible(self) -> bool:
        return self.status()["accessible"]

    def mount(self, volume_id: str | None = None) -> None:
        """挂载；不传 id 表示挂回盘上那一块（同一卷）。"""
        self._write_mount(True, volume_id if volume_id is not None else self.stored_id())

    def unmount(self) -> None:
        self._write_mount(False, None)

    # ---- 内容 ----
    def checkpoints_dir(self) -> Path:
        return self.dir / "checkpoints"

    def list_checkpoints(self) -> list[dict] | None:
        """返回检查点摘要列表；旧卷不可读时返回 None。"""
        if not self.accessible():
            return None
        base = self.checkpoints_dir()
        out = []
        if base.is_dir():
            for d in sorted(base.iterdir()):
                mf = d / "manifest.json"
                if d.is_dir() and mf.is_file():
                    try:
                        m = json.loads(mf.read_text(encoding="utf-8"))
                    except json.JSONDecodeError:
                        m = {"ckpt_id": d.name, "error": "manifest 损坏"}
                    m.setdefault("ckpt_id", d.name)
                    out.append(m)
        return out


class NewVolume:
    """新卷：容量限制、published/retained/staging 占用、峰值、领用单与历史。"""

    def __init__(self, root: Path):
        self.dir = Path(root) / "new_volume"
        self.published_root = self.dir / "published"
        self.retained_root = self.dir / "retained"
        self.staging_root = self.dir / "staging"
        self.state_file = self.dir / "state.json"
        for d in (self.published_root, self.retained_root, self.staging_root):
            d.mkdir(parents=True, exist_ok=True)
        self._state = self._load()

    def _load(self) -> dict:
        if self.state_file.is_file():
            try:
                state = json.loads(self.state_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                state = {}
            state.setdefault("capacity_bytes", 1 << 20)
            state.setdefault("published", None)
            state.setdefault("peak_bytes", 0)
            state.setdefault("requisitions", [])
            state.setdefault("op", None)
            state.setdefault("history", [])
            return state
        return {
            "capacity_bytes": 1 << 20,  # 默认 1 MiB
            "published": None,
            "peak_bytes": 0,
            "requisitions": [],
            "op": None,
            "history": [],
        }

    def save(self) -> None:
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._state, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        tmp.replace(self.state_file)

    # ---- 状态访问 ----
    @property
    def capacity(self) -> int:
        return int(self._state["capacity_bytes"])

    def set_capacity(self, capacity: int) -> None:
        self._state["capacity_bytes"] = int(capacity)

    @property
    def published(self) -> dict | None:
        return self._state["published"]

    @property
    def peak_bytes(self) -> int:
        return int(self._state["peak_bytes"])

    @property
    def history(self) -> list[dict]:
        return self._state["history"]

    @property
    def requisitions(self) -> list[dict]:
        return self._state["requisitions"]

    @property
    def op(self) -> dict | None:
        return self._state["op"]

    def published_bytes(self) -> int:
        return _npz_bytes(self.published_root)

    def retained_bytes(self) -> int:
        return _npz_bytes(self.retained_root)

    def staging_bytes(self) -> int:
        return _npz_bytes(self.staging_root)

    def usage_bytes(self) -> int:
        """当前 NPZ 占用：当前发布 + 保留旧片 + 本次暂存（各目录物理文件互斥，只计一次）。"""
        return (self.published_bytes() + self.retained_bytes()
                + self.staging_bytes())

    def bump_peak(self) -> None:
        usage = self.usage_bytes()
        if usage > int(self._state["peak_bytes"]):
            self._state["peak_bytes"] = usage

    def append_history(self, entry: dict) -> None:
        self._state["history"].append(entry)
        del self._state["history"][:-50]

    # ---- 目录定位 ----
    def pub_dir(self, pub_id: str) -> Path | None:
        """发布目录：先当前发布，再保留旧片；都没有返回 None。"""
        cur = self.published_root / pub_id
        if cur.is_dir():
            return cur
        ret = self.retained_root / pub_id
        if ret.is_dir():
            return ret
        return None

    def is_retained(self, pub_id: str) -> bool:
        return (self.retained_root / pub_id).is_dir()

    def list_retained(self) -> list[dict]:
        out = []
        if not self.retained_root.is_dir():
            return out
        for d in sorted(self.retained_root.iterdir()):
            if not d.is_dir():
                continue
            files = sorted(p.name for p in d.glob("rank_*.npz"))
            out.append({
                "pub_id": d.name,
                "bytes": _npz_bytes(d),
                "files": files,
                "npz_count": len(files),
            })
        return out

    def new_staging_dir(self, op_id: str) -> Path:
        d = self.staging_root / op_id
        d.mkdir(parents=True, exist_ok=True)
        return d


class ReshardService:
    """领用单 + 换版重分片的业务流程（线程安全，锁内只做短操作）。"""

    def __init__(self, data_dir: Path):
        data_dir = Path(data_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        self.old = OldVolume(data_dir)
        self.new = NewVolume(data_dir)
        self.lock = threading.RLock()
        self.cond = threading.Condition(self.lock)
        # 模拟卡住的闸门：set=放行，clear=卡住（写盘/回读卡住时签收仍可进行）
        self._write_gate = threading.Event()
        self._verify_gate = threading.Event()
        self._write_gate.set()
        self._verify_gate.set()
        self._threads: list[threading.Thread] = []
        self._resume_active_op()

    # ================================================================
    # 可读性
    # ================================================================
    def published_readable(self) -> bool | None:
        """当前发布是否可读；无发布返回 None。

        依赖旧卷的发布：旧卷卸载或卷 id 不符 -> 不可读；挂回同一卷 -> 恢复。
        保留旧片只来自不依赖旧卷的发布，领取不受挂载状态影响。
        """
        pub = self.new.published
        if pub is None:
            return None
        if not pub.get("requires_old_volume"):
            return True
        st = self.old.status()
        return bool(st["mounted"] and st["volume_id"] == pub.get("old_volume_id"))

    # ================================================================
    # 领用单
    # ================================================================
    def _find_order(self, order_id: str) -> dict | None:
        for o in self.new.requisitions:
            if o["id"] == order_id:
                return o
        return None

    def open_order(self) -> dict | None:
        for o in self.new.requisitions:
            if o["status"] == "open":
                return o
        return None

    def open_requisition(self) -> dict:
        """为当前发布开领用单。开单只查发布记录，不查旧卷挂载状态。"""
        with self.lock:
            pub = self.new.published
            if pub is None:
                raise RequisitionError("当前没有发布记录，无法开领用单")
            if pub.get("requires_old_volume"):
                raise RequisitionError("当前发布依赖旧卷，不能开领用单"
                                       "（领用单仅面向不依赖旧卷的发布）")
            if self.open_order() is not None:
                raise RequisitionError("已存在未结单，同时最多一张未结单；"
                                       "请先收齐或作废当前领用单")
            order = {
                "id": f"req-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}",
                "pub_id": pub["id"],
                "ranks": int(pub["ranks"]),
                "signed_ranks": [],
                "status": "open",
                "created_at": _now(),
                "closed_at": None,
            }
            self.new.requisitions.append(order)
            self.new.save()
            return dict(order)

    def sign_rank(self, order_id: str, rank: int) -> dict:
        """签收某个 rank。同单同 rank 重报只计一次；旧单回执不能推进新单。

        签收即释放：无论该发布是当前发布还是保留旧片，对应 NPZ 物理文件立即删除
        （rank 已凭单号下载过原片，签收后不再需要领取）。
        """
        with self.lock:
            order = self._find_order(order_id)
            if order is None:
                raise RequisitionError(f"领用单 {order_id} 不存在")
            if order["status"] != "open":
                raise RequisitionError(f"领用单 {order_id} 已{order['status']}，"
                                       "旧单回执不能推进新单")
            if not 0 <= rank < int(order["ranks"]):
                raise RequisitionError(f"rank {rank} 超出范围 [0, {order['ranks']})")
            duplicate = rank in order["signed_ranks"]
            if not duplicate:
                order["signed_ranks"].append(rank)
                order["signed_ranks"].sort()
            released = self._release_shard_locked(order["pub_id"], rank)
            if len(order["signed_ranks"]) == int(order["ranks"]):
                order["status"] = "signed"
                order["closed_at"] = _now()
            self.new.bump_peak()
            self.new.save()
            self.cond.notify_all()  # 通知等空间的重分片
            return {
                "order": dict(order),
                "duplicate": duplicate,
                "released_bytes": released,
                "remaining": sorted(
                    set(range(order["ranks"])) - set(order["signed_ranks"])
                ),
            }

    def _release_shard_locked(self, pub_id: str, rank: int) -> int:
        """删除某个发布（当前或保留）的指定 rank 分片，返回释放字节；空目录顺带清理。"""
        d = self.new.pub_dir(pub_id)
        if d is None:
            return 0
        f = d / f"rank_{rank}.npz"
        if not f.is_file():
            return 0
        released = f.stat().st_size
        f.unlink()
        if self.new.is_retained(pub_id) and not any(d.glob("rank_*.npz")):
            shutil.rmtree(d, ignore_errors=True)
        return released

    def void_order(self, order_id: str) -> dict:
        """作废未结单；该单关联的旧片（保留旧片或当前发布）整组释放。"""
        with self.lock:
            order = self._find_order(order_id)
            if order is None:
                raise RequisitionError(f"领用单 {order_id} 不存在")
            if order["status"] != "open":
                raise RequisitionError(f"领用单 {order_id} 已{order['status']}，无需作废")
            order["status"] = "void"
            order["closed_at"] = _now()
            released = self._release_pub_shards_locked(order["pub_id"])
            self.new.bump_peak()
            self.new.save()
            self.cond.notify_all()
            return {"order": dict(order), "released_bytes": released}

    def release_retained(self, pub_id: str) -> int:
        """释放保留旧片：若有对应未结单则连单一并作废；没有单的孤儿旧片直接删。"""
        with self.lock:
            order = next((o for o in self.new.requisitions
                          if o["pub_id"] == pub_id and o["status"] == "open"), None)
            if order is not None:
                order["status"] = "void"
                order["closed_at"] = _now()
            released = self._release_pub_shards_locked(pub_id)
            self.new.bump_peak()
            self.new.save()
            self.cond.notify_all()
            return released

    def _release_pub_shards_locked(self, pub_id: str) -> int:
        """释放某发布的全部 NPZ：保留目录直接删；当前发布先整体挪到 retained 再删，
        保证当前发布指针之外不残留活动目录。"""
        retained_dir = self.new.retained_root / pub_id
        if retained_dir.is_dir():
            return self._release_retained_locked(pub_id)
        cur_dir = self.new.published_root / pub_id
        if not cur_dir.is_dir():
            return 0
        released = _npz_bytes(cur_dir)
        shutil.move(str(cur_dir), str(retained_dir))
        shutil.rmtree(retained_dir, ignore_errors=True)
        return released

    def _release_retained_locked(self, pub_id: str) -> int:
        d = self.new.retained_root / pub_id
        if not d.is_dir():
            return 0
        released = _npz_bytes(d)
        shutil.rmtree(d, ignore_errors=True)
        return released

    def _releasable_potential_locked(self) -> int:
        """通过签收/作废/释放可腾出的 NPZ 字节总量：

        - 保留旧片整组（有单随签收/作废释放，无单孤儿可手动释放）；
        - 当前发布中未结单、未签收的 rank 分片（随签收/作废释放；
          已签收的文件在签收时已物理删除，不再计入）。
        没有未结单的当前发布不属于可自动腾退空间。
        """
        total = self.new.retained_bytes()
        pub = self.new.published
        if pub is not None:
            order = next((o for o in self.new.requisitions
                          if o["pub_id"] == pub["id"] and o["status"] == "open"), None)
            if order is not None:
                signed = set(order["signed_ranks"])
                d = self.new.published_root / pub["id"]
                for r in range(int(pub["ranks"])):
                    if r in signed:
                        continue
                    f = d / f"rank_{r}.npz"
                    if f.is_file():
                        total += f.stat().st_size
        return total

    def download_path(self, order_id: str, rank: int) -> tuple[Path, str]:
        """凭单号 + rank 定位原 NPZ（不复制，直接发原文件）。"""
        with self.lock:
            order = self._find_order(order_id)
            if order is None:
                raise RequisitionError(f"领用单 {order_id} 不存在")
            if not 0 <= rank < int(order["ranks"]):
                raise RequisitionError(f"rank {rank} 超出范围 [0, {order['ranks']})")
            d = self.new.pub_dir(order["pub_id"])
            if d is None:
                raise RequisitionError("该单对应的分片已释放（签收或作废后旧片被回收）")
            path = d / f"rank_{rank}.npz"
            if not path.is_file():
                raise RequisitionError(f"rank_{rank}.npz 已释放或不存在")
            return path, f"{order['pub_id']}_{order['id']}_rank_{rank}.npz"

    # ================================================================
    # 重分片（后台）
    # ================================================================
    def start_reshard(self, ckpt_id: str, n_new: int, capacity: int,
                      simulate_write_fail: bool = False,
                      simulate_write_stall: bool = False,
                      simulate_verify_stall: bool = False,
                      wait_timeout: float | None = None) -> dict:
        """启动后台重分片，立即返回 op 记录；拒绝并发任务。"""
        with self.lock:
            if self.new.op is not None and self.new.op.get("status") in ACTIVE_STATUSES:
                raise RequisitionError("已有重分片任务进行中，请等其结束")
            if capacity < 0:
                raise RequisitionError("新卷容量必须 >= 0")
            if n_new < 1:
                raise RequisitionError("新 rank 数必须 >= 1")
            self.new.set_capacity(capacity)
            op_id = f"op-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
            self.new.new_staging_dir(op_id)
            op = {
                "id": op_id,
                "epoch": 1,
                "time": _now(),
                "ckpt_id": ckpt_id,
                "n_new": int(n_new),
                "capacity": int(capacity),
                "status": "starting",
                "staged_ranks": [],
                "staged_bytes": 0,
                "waiting_rank": None,
                "waited_seconds": 0.0,
                "reason": None,
                "simulate_write_fail": bool(simulate_write_fail),
                "simulate_write_stall": bool(simulate_write_stall),
                "simulate_verify_stall": bool(simulate_verify_stall),
                "wait_timeout": float(DEFAULT_WAIT_TIMEOUT
                                      if wait_timeout is None else wait_timeout),
            }
            self.new._state["op"] = op
            self.new.save()
        if simulate_write_stall:
            self._write_gate.clear()
        else:
            self._write_gate.set()
        if simulate_verify_stall:
            self._verify_gate.clear()
        else:
            self._verify_gate.set()
        t = threading.Thread(target=self._worker,
                             args=(op_id, int(op["epoch"])), daemon=True)
        t.start()
        self._threads.append(t)
        return dict(op)

    def _resume_active_op(self) -> None:
        """正常重启后恢复未完成任务：已暂存分片保留，续写不重做。

        提升 op 租约代次（epoch）：若旧进程的残留线程还活着，会因代次不符自动退出。
        """
        op = self.new.op
        if op is None or op.get("status") not in ACTIVE_STATUSES:
            return
        with self.lock:
            op["epoch"] = int(op.get("epoch", 1)) + 1
            self.new.save()
            epoch = op["epoch"]
        # 重启后模拟闸门默认放行，可由网页/接口再次置位
        self._write_gate.set()
        self._verify_gate.set()
        t = threading.Thread(target=self._worker, args=(op["id"], epoch), daemon=True)
        t.start()
        self._threads.append(t)

    def wait_op_terminal(self, timeout: float = 60.0,
                         op_id: str | None = None) -> dict | None:
        """测试辅助：等待任务结束，返回其终态记录（含已进历史的任务）。

        传 op_id 时只等该任务，避免同目录里多次任务互相串结果。
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.lock:
                op = self.new.op
                if op is not None and (op_id is None or op.get("id") == op_id):
                    if op.get("status") in TERMINAL_STATUSES:
                        return dict(op)
                if op_id is not None:
                    hit = next((h for h in reversed(self.new.history)
                                if h["id"] == op_id), None)
                    if hit is not None:
                        return dict(hit)
                elif op is None and self.new.history:
                    return dict(self.new.history[-1])
            time.sleep(0.02)
        if op_id is not None:
            hit = next((h for h in reversed(self.new.history)
                        if h["id"] == op_id), None)
            if hit is not None:
                return dict(hit)
        return dict(self.new.op) if self.new.op else (
            dict(self.new.history[-1]) if self.new.history else None)

    # ---- 模拟卡住的控制 ----
    def resume_write(self) -> None:
        self._write_gate.set()

    def resume_verify(self) -> None:
        self._verify_gate.set()

    def _epoch_current(self, op_id: str, epoch: int) -> bool:
        """租约检查：op 仍归本线程（未被重启后的新实例接管）。"""
        with self.lock:
            op = self.new.op
            return op is not None and op.get("id") == op_id \
                and int(op.get("epoch", 1)) == epoch

    def _gate_wait(self, op: dict, gate: threading.Event, status: str,
                   epoch: int) -> None:
        # 至少让第一片落盘后才进入模拟卡住，保证卡住时已有暂存分片可演示续写
        if not op.get("staged_ranks"):
            return
        while not gate.is_set():
            if not self._epoch_current(op["id"], epoch):
                raise ReshardError("任务已被重启后的新实例接管，旧线程退出")
            with self.lock:
                op["status"] = status
                self.new.save()
            time.sleep(0.05)

    # ---- 工作线程主流程 ----
    def _worker(self, op_id: str, epoch: int) -> None:
        with self.lock:
            op = self.new.op
            staging_dir = self.new.staging_root / op_id
            params = dict(op) if op else None
        if params is None or int(params.get("epoch", 1)) != epoch:
            return  # 已被新实例接管
        try:
            self._do_run(op, staging_dir, params, epoch)
        except ReshardError as exc:
            if self._epoch_current(op_id, epoch):
                self._fail(op_id, str(exc), staging_dir)
        except Exception as exc:  # noqa: BLE001 - 未预期错误同样保留原发布
            if self._epoch_current(op_id, epoch):
                self._fail(op_id, f"内部错误: {exc!r}", staging_dir)

    def _do_run(self, op: dict, staging_dir: Path, params: dict,
                epoch: int) -> None:
        n_new = int(params["n_new"])
        ckpt_id = params["ckpt_id"]
        wait_timeout = float(params["wait_timeout"])

        with self.lock:
            op["status"] = "running"
            self.new.save()

        # 1) 读源 + 校验（缺片 / 训练步不一致 / 段长度），旧卷不可读在此失败
        if not self.old.accessible():
            raise SourceUnreadableError("旧卷未挂载或挂载了不同的卷，源检查点不可读")
        src = load_source_checkpoint(self.old.checkpoints_dir() / ckpt_id)

        # 2) 三个数组按同一全局下标连续等分，余数给低 rank；先全部序列化拿精确字节
        shards = {k: reshard_arrays(src.arrays[k], n_new) for k in ARRAY_KEYS}
        sizes = split_sizes(src.total, n_new)
        payloads = [
            serialize_shard({k: shards[k][r] for k in ARRAY_KEYS}, src.step)
            for r in range(n_new)
        ]

        # 3) 逐片暂存：续写不重做已暂存分片；容量不够则等空间
        for r in range(n_new):
            if not self._epoch_current(op["id"], epoch):
                raise ReshardError("任务已被重启后的新实例接管，旧线程退出")
            path = staging_dir / f"rank_{r}.npz"
            with self.lock:
                done = r in op["staged_ranks"] and path.is_file() \
                    and path.stat().st_size == len(payloads[r])
            if done:
                continue
            self._gate_wait(op, self._write_gate, "blocked_write", epoch)
            if params["simulate_write_fail"] and r == n_new // 2:
                raise SimulatedWriteError(f"模拟写失败: 写入 rank_{r}.npz 时出错")
            self._write_when_space(op, r, path, payloads[r], wait_timeout, epoch)

        # 4) 回读卡住模拟 + 全套回读校验（写盘/回读卡住时签收仍可完成）
        self._gate_wait(op, self._verify_gate, "blocked_verify", epoch)
        if not self._epoch_current(op["id"], epoch):
            raise ReshardError("任务已被重启后的新实例接管，旧线程退出")
        with self.lock:
            op["status"] = "verifying"
            self.new.save()
        shard_files = [staging_dir / f"rank_{r}.npz" for r in range(n_new)]
        verify_shards(shard_files, sizes, src.step, src)

        # 5) 发布：换版只保留未签收旧片，新套原子落位
        if not self._epoch_current(op["id"], epoch):
            raise ReshardError("任务已被重启后的新实例接管，旧线程退出")
        record = self._publish_new_version(op, src, n_new, sizes, staging_dir)

        with self.lock:
            if int(self.new.op.get("epoch", 1)) != epoch:
                return  # 已被接管，终态由新线程写
            op["status"] = "published"
            op["reason"] = None
            op["waiting_rank"] = None
            history = dict(op)
            history.update({
                "publish_id": record["id"],
                "step": src.step,
                "staged_bytes": _npz_bytes(staging_dir) if staging_dir.exists() else
                                int(op.get("staged_bytes", 0)),
            })
            self.new._state["op"] = None
            self.new.append_history(history)
            self.new.bump_peak()
            self.new.save()
            self.cond.notify_all()

    def _write_when_space(self, op: dict, rank: int, path: Path,
                          payload: bytes, wait_timeout: float,
                          epoch: int) -> None:
        """容量够才写盘（绝不超额）；不够且可腾退则等空间，累计超时即失败。"""
        need = len(payload)
        waited = 0.0
        while True:
            if not self._epoch_current(op["id"], epoch):
                raise ReshardError("任务已被重启后的新实例接管，旧线程退出")
            with self.cond:
                usage = self.new.usage_bytes()
                if usage + need <= self.new.capacity:
                    written = write_shard_bytes(path, payload)
                    op["staged_ranks"].append(rank)
                    op["staged_ranks"].sort()
                    op["staged_bytes"] = int(op.get("staged_bytes", 0)) + written
                    op["status"] = "running"
                    op["waiting_rank"] = None
                    op["waited_seconds"] = round(waited, 3)
                    self.new.bump_peak()
                    self.new.save()
                    return
                releasable = self._releasable_potential_locked()
                if usage - releasable + need > self.new.capacity:
                    raise CannotFreeSpaceError(
                        f"rank_{rank}.npz 需要 {need} B，即使腾退全部可释放旧片 "
                        f"{releasable} B 后仍超过容量 {self.new.capacity} B，"
                        "无法腾够空间"
                    )
                op["status"] = "waiting"
                op["waiting_rank"] = rank
                op["waited_seconds"] = round(waited, 3)
                self.new.save()
                remaining = wait_timeout - waited
                if remaining <= 0:
                    raise WaitSpaceTimeoutError(
                        f"累计等空间已满 {wait_timeout:.0f} 秒，rank_{rank}.npz "
                        f"仍放不下（当前占用 {usage} B + 需要 {need} B > "
                        f"容量 {self.new.capacity} B）"
                    )
            t0 = time.monotonic()
            with self.cond:
                self.cond.wait(timeout=min(remaining, 1.0))
            waited += time.monotonic() - t0
            if waited >= wait_timeout:
                with self.lock:
                    op["waited_seconds"] = round(waited, 3)
                    self.new.save()
                raise WaitSpaceTimeoutError(
                    f"累计等空间已满 {wait_timeout:.0f} 秒，rank_{rank}.npz 仍放不下"
                )

    def _publish_new_version(self, op: dict, src, n_new: int,
                             sizes: list[int], staging_dir: Path) -> dict:
        """换版：旧当前发布挪为保留旧片。

        已签收 rank 的 NPZ 在签收时已物理删除，故移动后保留目录里天然只剩未签收旧片；
        若整组都已签收（目录为空）则不再保留。
        """
        with self.lock:
            old_pub = self.new.published
            if old_pub is not None:
                old_dir = self.new.published_root / old_pub["id"]
                retained_dir = self.new.retained_root / old_pub["id"]
                if old_dir.is_dir() and any(old_dir.glob("rank_*.npz")):
                    shutil.move(str(old_dir), str(retained_dir))
                elif old_dir.is_dir():
                    shutil.rmtree(old_dir, ignore_errors=True)

            pub_id = f"pub-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
            target = self.new.published_root / pub_id
            shutil.move(str(staging_dir), str(target))
            shard_bytes = {
                str(r): (target / f"rank_{r}.npz").stat().st_size
                for r in range(n_new)
            }
            old_st = self.old.status()
            record = {
                "id": pub_id,
                "source_ckpt": src.ckpt_id,
                "step": src.step,
                "ranks": n_new,
                "total_elems": src.total,
                "dtype": src.dtype,
                "shard_sizes": sizes,
                "shard_bytes": shard_bytes,
                "bytes": sum(shard_bytes.values()),
                "requires_old_volume": False,
                "old_volume_id": None,
                "created_at": _now(),
            }
            (target / "manifest.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            self.new._state["published"] = record
            self.new.bump_peak()
            self.new.save()
            return record

    def _fail(self, op_id: str, reason: str, staging_dir: Path) -> None:
        """失败：清理本次暂存，保留原发布和已生效签收，未签收原片仍可领取。"""
        with self.cond:
            op = self.new.op
            shutil.rmtree(staging_dir, ignore_errors=True)
            if op is not None and op.get("id") == op_id:
                op["status"] = "failed"
                op["reason"] = reason
                op["waiting_rank"] = None
                self.new.append_history(dict(op))
                self.new._state["op"] = None
                self.new.save()
            self.cond.notify_all()

    # ================================================================
    # 页面视图
    # ================================================================
    def orders_view(self) -> list[dict]:
        with self.lock:
            out = []
            for o in reversed(self.new.requisitions):
                retained = self.new.is_retained(o["pub_id"])
                out.append({
                    **o,
                    "signed_ranks": list(o["signed_ranks"]),
                    "remaining_ranks": sorted(
                        set(range(o["ranks"])) - set(o["signed_ranks"])
                    ),
                    "is_current": self.new.published is not None
                                   and o["pub_id"] == self.new.published["id"],
                    "is_retained": retained,
                })
            return out

    def retained_view(self) -> list[dict]:
        with self.lock:
            out = []
            for item in self.new.list_retained():
                order = next((o for o in self.new.requisitions
                              if o["pub_id"] == item["pub_id"]), None)
                out.append({
                    **item,
                    "order_id": order["id"] if order else None,
                    "order_status": order["status"] if order else None,
                })
            return out
