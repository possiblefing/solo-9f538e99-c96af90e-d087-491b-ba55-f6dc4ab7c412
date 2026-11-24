"""Flask 入口：检查点重分片 + 领用签收网页。

路由：
  GET  /                                   状态页（发布 / 领用单 / 保留旧片 / 重分片任务）
  POST /mount                              模拟卸载、挂回同一卷、挂载不同卷
  POST /reshard                            启动后台重分片（逐片暂存，容量不够则等空间）
  POST /simulate/resume                    放行模拟的写盘/回读卡住
  POST /requisitions/open                  为当前不依赖旧卷的发布开领用单
  POST /requisitions/sign                  凭单号签收某个 rank（重报只计一次）
  POST /requisitions/void                  作废未结单（释放对应保留旧片）
  POST /retained/release                   释放保留旧片（无单孤儿旧片或连带作废）
  GET  /claim/<order_id>/<rank>            凭单号 + rank 下载原 NPZ（不复制）
"""
from __future__ import annotations

import os
from pathlib import Path

from flask import (Flask, abort, flash, redirect, render_template, request,
                   send_file)

from sample_data import ensure_samples
from storage import RequisitionError, ReshardService

DATA_DIR = Path(os.environ.get("DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
OTHER_VOLUME_ID = "oldvol-different-000"

service = ReshardService(DATA_DIR)
ensure_samples(service.old)


def create_app() -> Flask:
    app = Flask(__name__)
    app.secret_key = os.environ.get("SECRET_KEY", "reshard-demo-secret")

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            old=service.old.status(),
            checkpoints=service.old.list_checkpoints(),
            new=service.new,
            published=service.new.published,
            readable=service.published_readable(),
            usage=service.new.usage_bytes(),
            op=service.new.op,
            orders=service.orders_view(),
            retained=service.retained_view(),
            history=list(reversed(service.new.history)),
        )

    @app.post("/mount")
    def mount():
        action = request.form.get("action")
        if action == "unmount":
            service.old.unmount()
            flash("旧卷已卸载。依赖旧卷的发布结果现在不可读；"
                  "领用单与保留旧片来自不依赖旧卷的发布，不受影响。", "warn")
        elif action == "mount_same":
            service.old.mount()
            flash(f"已挂回同一卷 {service.old.stored_id()}，依赖结果恢复可读。", "ok")
        elif action == "mount_other":
            service.old.mount(OTHER_VOLUME_ID)
            flash(f"已挂载另一块卷 {OTHER_VOLUME_ID}：卷 ID 不同，"
                  "旧卷内容与依赖它的结果仍不可读。", "warn")
        else:
            flash("未知挂载操作。", "err")
        return redirect("/")

    @app.post("/reshard")
    def reshard():
        ckpt_id = request.form.get("ckpt_id", "")
        try:
            n_new = int(request.form.get("n_new", ""))
            capacity = int(request.form.get("capacity", ""))
        except ValueError:
            flash("新 rank 数和新卷容量必须是整数。", "err")
            return redirect("/")
        try:
            op = service.start_reshard(
                ckpt_id=ckpt_id,
                n_new=n_new,
                capacity=capacity,
                simulate_write_fail=request.form.get("simulate_write_fail") == "on",
                simulate_write_stall=request.form.get("simulate_write_stall") == "on",
                simulate_verify_stall=request.form.get("simulate_verify_stall") == "on",
            )
        except RequisitionError as exc:
            flash(f"无法启动重分片：{exc}", "err")
            return redirect("/")
        flash(f"重分片 {op['id']} 已在后台启动（{n_new} 个新 rank，容量 {capacity} B）。"
              "容量不够时任务会进入等空间，可在页面观察进度。", "ok")
        return redirect("/")

    @app.post("/simulate/resume")
    def simulate_resume():
        which = request.form.get("which", "")
        if which in ("write", "both"):
            service.resume_write()
        if which in ("verify", "both"):
            service.resume_verify()
        flash("已放行模拟卡住的写盘/回读，任务继续。", "ok")
        return redirect("/")

    @app.post("/requisitions/open")
    def req_open():
        try:
            order = service.open_requisition()
        except RequisitionError as exc:
            flash(f"开单失败：{exc}", "err")
            return redirect("/")
        flash(f"领用单 {order['id']} 已开，针对发布 {order['pub_id']}，"
              f"共 {order['ranks']} 个 rank。各 rank 凭单号下载并签收。", "ok")
        return redirect("/")

    @app.post("/requisitions/sign")
    def req_sign():
        order_id = request.form.get("order_id", "")
        try:
            rank = int(request.form.get("rank", ""))
        except ValueError:
            flash("rank 必须是整数。", "err")
            return redirect("/")
        try:
            res = service.sign_rank(order_id, rank)
        except RequisitionError as exc:
            flash(f"签收失败：{exc}", "err")
            return redirect("/")
        order = res["order"]
        if res["duplicate"]:
            flash(f"rank {rank} 已在单 {order_id} 签收过，重报只计一次。", "warn")
        else:
            extra = (f"，释放旧片 {res['released_bytes']} B"
                     if res["released_bytes"] else "")
            flash(f"rank {rank} 签收成功{extra}。还差 rank："
                  f"{res['remaining'] if res['remaining'] else '无'}。", "ok")
        if order["status"] == "signed":
            flash(f"领用单 {order_id} 全部 rank 已收齐，可以开训。", "ok")
        return redirect("/")

    @app.post("/requisitions/void")
    def req_void():
        order_id = request.form.get("order_id", "")
        try:
            res = service.void_order(order_id)
        except RequisitionError as exc:
            flash(f"作废失败：{exc}", "err")
            return redirect("/")
        flash(f"领用单 {order_id} 已作废，释放保留旧片 {res['released_bytes']} B；"
              "未签收的原片不再可领取。", "warn")
        return redirect("/")

    @app.post("/retained/release")
    def retained_release():
        pub_id = request.form.get("pub_id", "")
        try:
            released = service.release_retained(pub_id)
        except RequisitionError as exc:
            flash(f"释放失败：{exc}", "err")
            return redirect("/")
        flash(f"保留旧片 {pub_id} 已释放 {released} B（对应未结单一并作废）。", "ok")
        return redirect("/")

    @app.get("/claim/<order_id>/<int:rank>")
    def claim(order_id: str, rank: int):
        try:
            path, download_name = service.download_path(order_id, rank)
        except RequisitionError as exc:
            abort(404, description=str(exc))
        return send_file(path, as_attachment=True, download_name=download_name)

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
