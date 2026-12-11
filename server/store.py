r"""持久化与历史管理。

目录布局（data/ 默认，全部可用 --data-dir 改）：
    data/uploads/<id>_<name>              上传的原始图片
    data/records/<taskId>/task.json       任务完整快照
    data/records/<taskId>/items/<id>.json 每张图的成果记录
    data/records/<taskId>/images/<id>.png 原图副本（复原用）
    data/state/queues.json / tasks.json  队列与任务状态（原子写）

每条 item 记录都完整保存：生成文本、原图、模型全快照、推理参数、
解码参数、batch 序号、队列批次、时间、耗时、显存峰值 —— 足以离线复原。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

SORT_FIELDS = {
    "finishedAt": "完成时间", "createdAt": "添加到队列时间",
    "modelName": "推理模型名", "queueBatch": "队列批次",
    "queueName": "队列名", "elapsedMs": "推理耗时", "name": "图片名",
}
NUMERIC_FIELDS = {"queueBatch", "batchIndex", "elapsedMs", "peakVramMb"}
_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def safe_id(value: Any, what: str = "ID") -> str:
    """v1.1：历史删除 / 查看接口直接拿 taskId、itemId 拼路径，需防 `../`。"""
    s = str(value or "").strip()
    if not s or ".." in s or "/" in s or "\\" in s or not _ID_RE.match(s):
        raise ValueError(f"非法{what}：{s[:60]}")
    return s


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


class Store:
    def __init__(self, data_dir: str | Path):
        self.root = Path(data_dir).resolve()
        self.uploads = self.root / "uploads"
        self.records = self.root / "records"
        self.state = self.root / "state"
        for d in (self.uploads, self.records, self.state):
            d.mkdir(parents=True, exist_ok=True)
        self.queues_file = self.state / "queues.json"
        self.tasks_file = self.state / "tasks.json"
        self.lock = threading.RLock()
        self._history_cache: list[dict[str, Any]] | None = None

    # ── 上传 ────────────────────────────────────────────────────────
    def save_upload(self, uid: str, name: str, raw: bytes) -> dict[str, Any]:
        safe = "".join(c for c in name if c not in '/\\:*?"<>|').strip() or "image.png"
        p = self.uploads / f"{uid}_{safe}"
        p.write_bytes(raw)
        return {"id": uid, "name": safe, "path": str(p), "size": len(raw)}

    # ── 任务 / 记录 ─────────────────────────────────────────────────
    def task_dir(self, task_id: str) -> Path:
        d = self.records / safe_id(task_id, "任务 ID")
        (d / "items").mkdir(parents=True, exist_ok=True)
        (d / "images").mkdir(parents=True, exist_ok=True)
        return d

    def save_task(self, task: dict[str, Any]) -> None:
        with self.lock:
            atomic_json(self.task_dir(task["id"]) / "task.json", task)
            self._history_cache = None

    def save_state(self, queues: list[dict[str, Any]],
                   tasks: list[dict[str, Any]]) -> None:
        with self.lock:
            atomic_json(self.queues_file, {"version": 1, "queues": queues})
            atomic_json(self.tasks_file, {"version": 1, "tasks": tasks})

    def load_state(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        q = read_json(self.queues_file, {}).get("queues") or []
        t = read_json(self.tasks_file, {}).get("tasks") or []
        # 重启后把中途 running 的任务改回 queued（worker 已随进程退出）
        for task in t:
            if task.get("status") in ("running", "loading"):
                task["status"] = "queued"
                for it in task.get("items") or []:
                    if it.get("status") == "running":
                        it["status"] = "pending"
                task["note"] = "服务重启，任务已自动回到队列"
        return q, t

    def copy_image(self, task_id: str, item_id: str, src: str) -> str:
        """把原图复制进记录目录，避免上传文件被清理后无法复原。"""
        p = Path(src)
        if not p.is_file():
            return ""
        ext = p.suffix.lower() or ".png"
        if ext not in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"):
            ext = ".png"
        dst = self.task_dir(task_id) / "images" / f"{item_id}{ext}"
        try:
            if p.resolve() != dst.resolve():
                shutil.copyfile(p, dst)
            return str(dst.relative_to(self.root)).replace("\\", "/")
        except OSError:
            return ""

    def save_item(self, task_id: str, item: dict[str, Any]) -> None:
        iid = safe_id(item.get("id"), "记录 ID")
        with self.lock:
            atomic_json(self.task_dir(task_id) / "items" / f"{iid}.json", item)
            self._history_cache = None

    def get_item(self, task_id: str, item_id: str) -> dict[str, Any] | None:
        iid = safe_id(item_id, "记录 ID")
        return read_json(self.task_dir(task_id) / "items" / f"{iid}.json", None)

    def append_derivative(self, task_id: str, item_id: str,
                          entry: dict[str, Any]) -> dict[str, Any] | None:
        """把翻译 / AI 后处理结果挂到原记录上，便于回溯「这条提示语怎么来的」。"""
        iid = safe_id(item_id, "记录 ID")
        with self.lock:
            f = self.task_dir(task_id) / "items" / f"{iid}.json"
            d = read_json(f, None)
            if not isinstance(d, dict):
                return None
            d.setdefault("derivatives", []).append(entry)
            atomic_json(f, d)
            self._history_cache = None
            return d

    def get_task_record(self, task_id: str) -> dict[str, Any] | None:
        tid = safe_id(task_id, "任务 ID")
        return read_json(self.records / tid / "task.json", None)

    # ── 历史 ────────────────────────────────────────────────────────
    def _scan(self) -> list[dict[str, Any]]:
        rows = []
        if not self.records.is_dir():
            return rows
        for f in sorted(self.records.rglob("items/*.json")):
            d = read_json(f, None)
            if isinstance(d, dict) and d.get("id"):
                rows.append(d)
        return rows

    def history(self, *, sort_by: str = "finishedAt", desc: bool = True,
                model: str = "", queue: str = "", status: str = "",
                keyword: str = "", limit: int = 0) -> dict[str, Any]:
        with self.lock:
            if self._history_cache is None:
                self._history_cache = self._scan()
            rows = list(self._history_cache)
        if model:
            rows = [r for r in rows if r.get("modelId") == model]
        if queue:
            rows = [r for r in rows if r.get("queueId") == queue]
        if status:
            rows = [r for r in rows if r.get("status") == status]
        if keyword:
            k = keyword.strip().lower()
            # v1.1：与前端 core.js filterRows 保持一致，任务名也应可搜
            rows = [r for r in rows
                    if k in str(r.get("text", "")).lower()
                    or k in str(r.get("name", "")).lower()
                    or k in str(r.get("taskName", "")).lower()
                    or k in str(r.get("error", "")).lower()]
        key = sort_by if sort_by in SORT_FIELDS else "finishedAt"

        def sort_key(r: dict[str, Any]):
            v = r.get(key)
            # v1.1 修复：旧版按「首个非 None 值」猜类型，一旦记录里既有
            # 字符串又有数字（或字段缺失）就会 str 与 int 比较抛 TypeError；
            # 数值字段按字符串排还会出现 10 < 9 的字典序错乱。
            if key in NUMERIC_FIELDS:
                try:
                    return (0, float(v if v is not None else 0))
                except (TypeError, ValueError):
                    return (0, 0.0)
            return (1, str(v if v is not None else ""))

        rows.sort(key=sort_key, reverse=desc)
        total = len(rows)
        if limit > 0:
            rows = rows[:limit]
        return {"items": rows, "total": total, "sortBy": key, "desc": desc,
                "fields": [{"id": k, "label": v} for k, v in SORT_FIELDS.items()]}

    def delete_item(self, task_id: str, item_id: str) -> bool:
        tid, iid = safe_id(task_id, "任务 ID"), safe_id(item_id, "记录 ID")
        with self.lock:
            f = self.records / tid / "items" / f"{iid}.json"
            item = read_json(f, None)
            if not item:
                return False
            img = item.get("imagePath")
            if img:
                try:
                    (self.root / img).unlink(missing_ok=True)
                except OSError:
                    pass
            f.unlink(missing_ok=True)
            self._history_cache = None
            return True

    def delete_task(self, task_id: str) -> int:
        d = self.records / safe_id(task_id, "任务 ID")
        if not d.is_dir():
            return 0
        n = len(list((d / "items").glob("*.json"))) if (d / "items").is_dir() else 0
        shutil.rmtree(d, ignore_errors=True)
        with self.lock:
            self._history_cache = None
        return n

    def stats(self) -> dict[str, Any]:
        h = self.history(limit=0)
        rows = h["items"]
        by_model: dict[str, int] = {}
        for r in rows:
            by_model[r.get("modelName", "")] = by_model.get(r.get("modelName", ""), 0) + 1
        return {"records": len(rows), "completed": sum(
            1 for r in rows if r.get("status") == "completed"),
            "failed": sum(1 for r in rows if r.get("status") == "failed"),
            "byModel": by_model}
