r"""任务队列引擎。

* 多个队列，各自可暂停/恢复、设 batchSize、调整任务顺序。
* 每个任务 = 1 张或多张图片；按 batchSize 切批送进 worker 的 infer_batch。
* 每个模型一个常驻 worker 进程（不同 conda env 互不污染），串行复用，
  避免每批都重新加载 18GB 权重。
* 每条图片完成后写入一条完整 item 记录（文本 / 原图 / 模型快照 /
  推理参数 / 解码参数 / 批次 / 时间 / 耗时），足以离线复原。
* 所有状态原子落盘；服务重启后 running 自动回 queued。
"""
from __future__ import annotations

import collections
import copy
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from . import hf as hflib
from . import proxy as proxylib
from .models import ModelRegistry, merge_runtime, worker_fingerprint
from .store import Store, now

TERMINAL = ("completed", "failed", "canceled")
ACTIVE = ("queued", "running", "loading", "paused")

# v1.1.2：旧工程 v5.3.5 的 backend/services/vision_backends/backends.py 里
# _ENV_NAMES = {"joy": "joy", "qwen3b": "qwen25", "wd14": "wd14"}，
# _resolve_python() 在 python="auto" 时会主动去找这些**命名 env**：
#   PA_VISION_<NAME>_PYTHON → modelsDir/envs/<name>/python(.exe) →
#   conda envs/<name>/python(.exe) → 最后才 sys.executable。
# 影境 v1.1.1 的 auto 只看 CAPTION_<ID>_PYTHON → CONDA_PREFIX → sys.executable，
# 于是 qwen3b / joy 落到「启动 app.py 的那个解释器」上，与旧工程实际跑的
# env 不是同一个：qwen3b 报 4.48.3 不认识 qwen2_5_vl，joy 报缺 bitsandbytes。
# 这里补齐旧工程的查找规则，并保留来源说明，便于诊断与界面展示。
LEGACY_ENV_NAMES: dict[str, str] = {
    "qwen3b": "qwen25",
    "joy": "joy",
    "joy-nf4": "joy",
    "wd14": "wd14",
}

# 旧工程用 PA_VISION_*；影境用 CAPTION_*。两者都认，方便直接沿用原配置。
GENERIC_PYTHON_VARS = ("CAPTION_VISION_PYTHON", "PA_VISION_PYTHON")

# v1.2.3：auto 不再「找到第一个 env 就用」，而是按模型所需能力验证候选。
# 典型场景：通用变量把 6 个模型都指到 multi_vlm，而该 env 的 bitsandbytes
# 因 triton.ops 缺失处于「装了但导入失败」状态 —— JoyCaption 报「没装 bnb」、
# Qwen2.5-VL-AWQ 报 transformers bnb integration 导入失败，其实是同一个根因。
# 只对这些有历史 env 名、依赖最容易冲突的模型启用；Florence / Qwen2-VL
# 保持原解析逻辑，避免动到已经跑通的模型。
PROBE_ADAPTERS = frozenset({"qwen25vl", "joy", "wd14"})
PROBE_CODE: dict[str, str] = {
    "wd14": "import onnxruntime, numpy, PIL; print('CAPTION_PROBE_OK')",
    "joy": (
        "import importlib.util as u\n"
        "import torch, transformers\n"
        "from transformers import LlavaForConditionalGeneration\n"
        "assert u.find_spec('bitsandbytes') is not None, 'bnb missing'\n"
        "import bitsandbytes\n"
        "print('CAPTION_PROBE_OK')\n"),
    "qwen25vl": (
        "import importlib.util as u\n"
        "import torch, transformers\n"
        "from transformers import Qwen2_5_VLForConditionalGeneration\n"
        "if u.find_spec('bitsandbytes'):\n"
        "    import bitsandbytes\n"
        "print('CAPTION_PROBE_OK')\n"),
}
_PROBE_CACHE: dict[tuple[str, str], tuple[float, bool | None, str]] = {}
_PROBE_LOCK = threading.Lock()


def probe_python(py: str, adapter: str, ttl: float = 45.0
                 ) -> tuple[bool | None, str]:
    """返回 (通过?, 详情)。``None`` = 无法执行探测（沿用旧行为，不否决候选）。"""
    if adapter not in PROBE_CODE:
        return None, "该 adapter 无需能力探测"
    key = (str(py), adapter)
    with _PROBE_LOCK:
        hit = _PROBE_CACHE.get(key)
        if hit and time.monotonic() - hit[0] < ttl:
            return hit[1], hit[2]
    try:
        r = subprocess.run(
            [str(py), "-c", PROBE_CODE[adapter]],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
            encoding="utf-8", errors="replace")
        if r.returncode == 0 and "CAPTION_PROBE_OK" in (r.stdout or ""):
            ok, detail = True, "能力探测通过"
        else:
            tail = ((r.stderr or "").strip().splitlines()
                    or ["所需依赖导入失败"])[-1][:160]
            ok, detail = False, f"缺依赖：{tail}"
    except (OSError, subprocess.TimeoutExpired) as e:
        # 假路径 / 非可执行文件 / 探测超时：无法判定，保持旧工程的优先级
        ok, detail = None, f"无法执行探测（{type(e).__name__}）"
    with _PROBE_LOCK:
        _PROBE_CACHE[key] = (time.monotonic(), ok, detail)
    return ok, detail


def uid(prefix: str) -> str:
    return f"{prefix}_{datetime.now().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:8]}"


class Worker:
    """一个常驻 worker 进程；stdin/stdout 一行 JSON。"""

    def __init__(self, model: dict[str, Any], worker_file: str | Path,
                 on_diag=None, proxy: dict[str, Any] | None = None,
                 hf: dict[str, Any] | None = None):
        self.model = model
        self.worker_file = Path(worker_file).resolve()
        self.on_diag = on_diag or (lambda s: None)
        # v1.2：代理以标准环境变量注入，huggingface_hub / requests 与
        # worker 内的 REST 适配器会自动读取；noProxy 绕过本机服务。
        self.proxy = proxylib.normalize(proxy)
        # v1.2.1：HF_ENDPOINT / HF_HUB_OFFLINE / HF_TOKEN / 缓存目录显式注入，
        # 不再依赖「系统环境变量恰好继承到子进程」。
        self.hf = hflib.normalize(hf)
        self.proc: subprocess.Popen | None = None
        self._q: queue.Queue = queue.Queue()
        self.lock = threading.RLock()
        self.ready_info: dict[str, Any] = {}
        self.fingerprint: tuple = ()          # v1.1：启动时固化的模型配置
        self.stderr_lines: collections.deque = collections.deque(maxlen=40)

    def _legacy_env_candidates(self, env_name: str):
        """复刻旧工程 _resolve_python 的「命名 env」查找，附带来源说明。"""
        roots: list[tuple[Path, str]] = []
        for var in ("CAPTION_MODELS_DIR", "PA_VISION_MODELS_DIR",
                    "MODELS_DIR", "PA_VISION_MODELS_ROOT"):
            v = os.environ.get(var, "").strip()
            if v:
                roots.append((Path(v), f"{var}"))
        # 项目所在目录树往上找 3 层：用户常把影境解压在旧工程同级/子目录里
        here = Path(__file__).resolve().parent.parent
        for up in (here, here.parent, here.parent.parent):
            roots.append((up, "项目同级目录"))
        home = Path.home()
        conda_bases = [
            home / "anaconda3", home / "miniconda3",
            home / "AppData" / "Local" / "anaconda3",
            Path("C:/ProgramData/anaconda3"), Path("C:/ProgramData/miniconda3"),
        ]
        cp = os.environ.get("CONDA_PREFIX", "").strip()
        if cp:
            conda_bases.insert(0, Path(cp).parent)
        for base in conda_bases:
            roots.append((base, "conda envs"))

        seen: set[str] = set()
        for root, label in roots:
            for rel in (Path("envs") / env_name, Path(env_name)):
                d = root / rel
                for fn in ("python.exe", "bin/python", "Scripts/python.exe"):
                    p = str(d / fn)
                    if p in seen:
                        continue
                    seen.add(p)
                    yield p, f"旧工程同名 env（{label} → {env_name}）"

    def resolve_python(self) -> tuple[str, str]:
        """返回 (解释器绝对路径, 来源说明)。来源会显示在诊断与模型卡片上。

        v1.2.3：auto 模式先按优先级收集候选，再对容易冲突的 adapter 做能力
        探测，挑第一个真正能 import 所需依赖的解释器。显式指定的 python 仍
        最高优先、不探测（避免「我明明指定了却不用」）。
        """
        m = self.model
        if m.get("adapter") in ("mock", "rest"):
            return sys.executable, "演示 / REST 模型固定用主程序解释器"
        configured = str(m.get("python") or "auto").strip()
        if configured and configured != "auto":
            return configured, "模型配置里显式指定"

        candidates: list[tuple[str, str]] = []
        mid = str(m.get("id", "")).upper().replace("-", "_")
        for var in (f"CAPTION_{mid}_PYTHON", f"PA_VISION_{mid}_PYTHON"):
            v = os.environ.get(var, "").strip()
            if v and Path(v).is_file():
                candidates.append((v, f"环境变量 {var}"))
        for var in GENERIC_PYTHON_VARS:
            v = os.environ.get(var, "").strip()
            if v and Path(v).is_file():
                candidates.append((v, f"环境变量 {var}"))

        env_name = LEGACY_ENV_NAMES.get(str(m.get("id", "")), "")
        if env_name:
            for p, why in self._legacy_env_candidates(env_name):
                if Path(p).is_file():
                    candidates.append((p, why))

        cp = os.environ.get("CONDA_PREFIX", "").strip()
        if cp:
            for fn in ("python.exe", "bin/python"):
                p = str(Path(cp) / fn)
                if Path(p).is_file():
                    candidates.append((p, "当前 CONDA_PREFIX"))
        for c in (sys.executable, shutil.which("python3") or "",
                  shutil.which("python") or ""):
            if c and Path(c).is_file():
                candidates.append((c, "回退：启动 app.py 的解释器"
                                      "（未找到该模型的专用 env）"))
        if not candidates:
            return sys.executable, "回退：sys.executable"

        adapter = str(m.get("adapter", ""))
        if adapter not in PROBE_ADAPTERS:
            return candidates[0][0], candidates[0][1]

        reasons: list[str] = []
        for py, why in candidates:
            ok, detail = probe_python(py, adapter)
            if ok is not False:            # True 或「无法验证」都沿用旧优先级
                suffix = f" · {detail}" if ok is True else ""
                return py, why + suffix
            reasons.append(f"{py} → {detail}")
        # 所有候选都探测失败：仍用第一个（与旧行为一致），但把原因写进来源
        return candidates[0][0], (
            candidates[0][1] + " · 能力探测均未通过（"
            + "；".join(reasons[:3]) + "）；请修复对应 env 或显式指定 python")

    def _python(self) -> str:
        return self.resolve_python()[0]

    def _reader(self):
        assert self.proc and self.proc.stdout
        # v1.1：必须绑定启动时那一代的队列。旧进程退出时若仍写 self._q，
        # 会把 "worker 已退出" 投进新进程的队列，导致下一次请求协议错位。
        q = self._q
        for line in self.proc.stdout:
            try:
                q.put(json.loads(line))
            except Exception:
                q.put({"ok": False, "error": "worker 输出不是 JSON"})
        q.put({"ok": False, "error": "worker 已退出",
               "stderr": self._stderr_tail()})

    def _err_reader(self):
        assert self.proc and self.proc.stderr
        for line in self.proc.stderr:
            self.stderr_lines.append(str(line).rstrip()[:400])

    def _stderr_tail(self) -> str:
        return "\n".join(list(self.stderr_lines)[-12:])

    def start(self) -> dict[str, Any]:
        with self.lock:
            if self.proc and self.proc.poll() is None and self.ready_info:
                return self.ready_info
            self.stop()
            cfg = json.dumps(self.model, ensure_ascii=True)  # 纯 ASCII，避开 GBK
            env = dict(os.environ)
            env["PYTHONUTF8"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env.update(proxylib.env_overrides(self.proxy))
            env.update(hflib.env_overrides(self.hf))
            py, why = self.resolve_python()
            self.on_diag(f"启动 worker：model={self.model.get('id')} "
                         f"python={py}（{why}） · proxy="
                         f"{proxylib.describe(self.proxy)} · hf="
                         f"{hflib.describe(self.hf)}")
            self.proc = subprocess.Popen(
                [py, str(self.worker_file), "--config-json", cfg],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, encoding="utf-8",
                errors="replace", bufsize=1, env=env)
            self._q = queue.Queue()
            self.stderr_lines.clear()
            threading.Thread(target=self._reader, daemon=True).start()
            threading.Thread(target=self._err_reader, daemon=True).start()
            try:
                first = self._q.get(timeout=20)
            except queue.Empty as e:
                raise RuntimeError("worker 20 秒内未发出 ready 握手；stderr: "
                                   + self._stderr_tail()[:400]) from e
            if not first.get("ok") or not first.get("ready"):
                raise RuntimeError(f"worker 握手失败：{first}；stderr: "
                                   + self._stderr_tail()[:400])
            self.ready_info = first
            return first

    def request(self, req: dict[str, Any], timeout: float = 600) -> dict[str, Any]:
        self.start()
        assert self.proc and self.proc.stdin
        with self.lock:
            try:
                self.proc.stdin.write(json.dumps(req, ensure_ascii=True) + "\n")
                self.proc.stdin.flush()
            except (BrokenPipeError, OSError) as e:
                self.stop()
                raise RuntimeError(f"worker 写入失败：{e}") from e
            try:
                resp = self._q.get(timeout=timeout)
            except queue.Empty as e:
                self.stop()
                raise RuntimeError(f"worker 推理超时（{timeout}s），已销毁进程") from e
        if not resp.get("ok"):
            tail = self._stderr_tail()
            raise RuntimeError(str(resp.get("error") or "worker 返回失败")
                               + (f"；stderr: {tail[-400:]}" if tail else ""))
        return resp

    def stop(self) -> None:
        p = self.proc
        self.proc = None
        self.ready_info = {}
        if not p:
            return
        try:
            if p.poll() is None and p.stdin:
                p.stdin.write(json.dumps({"op": "unload"}) + "\n")
                p.stdin.flush()
                p.wait(timeout=3)
        except Exception:
            pass
        try:
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=3)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass


class CaptionEngine:
    def __init__(self, store: Store, registry: ModelRegistry,
                 worker_file: str | Path | None = None,
                 settings: dict[str, Any] | None = None,
                 on_event=None, proxy: dict[str, Any] | None = None,
                 hf: dict[str, Any] | None = None):
        self.store = store
        self.registry = registry
        self.worker_file = worker_file or (Path(__file__).with_name("vision_worker.py"))
        self.settings = settings or {}
        self.proxy = proxylib.normalize(proxy)
        self.hf = hflib.normalize(hf)
        self.on_event = on_event or (lambda *a: None)
        self.lock = threading.RLock()
        self.workers: dict[str, Worker] = {}
        self.queues, self.tasks = store.load_state()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._diag: list[str] = []
        self.default_queue()

    def set_proxy(self, spec: dict[str, Any] | None) -> None:
        """保存设置后刷新；已运行的 worker 会因指纹变化自动重建。"""
        self.proxy = proxylib.normalize(spec)

    def set_hf(self, spec: dict[str, Any] | None) -> None:
        """保存设置后刷新 HF 下载源；已运行的 worker 会自动重建。"""
        self.hf = hflib.normalize(spec)

    # ── 诊断 ────────────────────────────────────────────────────────
    def diag(self, msg: str) -> None:
        line = f"[{now()}] {msg}"
        self._diag.append(line)
        if len(self._diag) > 200:
            self._diag = self._diag[-200:]
        self.on_event("diag", {"message": line})

    def diagnostics(self) -> dict[str, Any]:
        with self.lock:
            ws = {k: {"model": k, "alive": bool(w.proc and w.proc.poll() is None),
                      "python": w._python(), "ready": w.ready_info}
                  for k, w in self.workers.items()}
            return {"logs": list(self._diag[-80:]), "workers": ws,
                    "running": not self._stop.is_set()}

    # ── 持久化 ──────────────────────────────────────────────────────
    def _save(self) -> None:
        self.store.save_state(self.queues, self.tasks)
        self.on_event("state", self.snapshot())

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {"queues": copy.deepcopy(self.queues),
                    "tasks": copy.deepcopy(self.tasks)}

    # ── 队列管理 ────────────────────────────────────────────────────
    def default_queue(self) -> None:
        if not self.queues:
            self.queues = [{"id": "q_default", "name": "默认队列",
                            "status": "running", "batchSize": 4,
                            "createdAt": now(), "taskIds": []}]
            self._save()

    def add_queue(self, name: str, batch_size: int = 4) -> dict[str, Any]:
        with self.lock:
            q = {"id": uid("q"), "name": (name or "新队列").strip()[:60],
                 "status": "running", "batchSize": max(1, min(64, int(batch_size))),
                 "createdAt": now(), "taskIds": []}
            self.queues.append(q)
            self._save()
        self.diag(f"新建队列 {q['name']}（batch={q['batchSize']}）")
        self._wake.set()
        return q

    def get_queue(self, qid: str) -> dict[str, Any]:
        return next((q for q in self.queues if q["id"] == qid), None)

    def update_queue(self, qid: str, patch: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            q = self.get_queue(qid)
            if not q:
                raise KeyError(qid)
            if "name" in patch:
                q["name"] = str(patch["name"]).strip()[:60] or q["name"]
            if "batchSize" in patch:
                q["batchSize"] = max(1, min(64, int(patch["batchSize"])))
            if "status" in patch and patch["status"] in ("running", "paused"):
                q["status"] = patch["status"]
            self._save()
        self.diag(f"队列 {q['name']} 更新：{patch}")
        self._wake.set()
        return q

    def delete_queue(self, qid: str, move_to: str = "") -> dict[str, Any]:
        with self.lock:
            q = self.get_queue(qid)
            if not q:
                raise KeyError(qid)
            if len(self.queues) == 1:
                raise ValueError("至少保留一个队列")
            target = move_to or next((x["id"] for x in self.queues
                                      if x["id"] != qid), "")
            moved = 0
            target_q = self.get_queue(target)
            if not target_q:
                raise ValueError("找不到迁移目标队列")
            for t in self.tasks:
                if t["queueId"] == qid and t["status"] not in TERMINAL:
                    t["queueId"] = target
                    t["queueName"] = target_q["name"]
                    # v1.1 修复：旧版只改任务的 queueId，没把 tid 加入目标队列
                    # 的 taskIds，_next_task 永远遍历不到，任务被静默孤立。
                    target_q.setdefault("taskIds", []).append(t["id"])
                    moved += 1
            self.queues = [x for x in self.queues if x["id"] != qid]
            self._save()
        self.diag(f"删除队列 {q['name']}，{moved} 个未完成任务移至其它队列")
        return {"removed": q["name"], "moved": moved}

    def reorder_queue(self, qid: str, task_ids: list[str]) -> dict[str, Any]:
        with self.lock:
            q = self.get_queue(qid)
            if not q:
                raise KeyError(qid)
            own = set(q.get("taskIds") or [])
            # v1.1：只接受本来就属于本队列的 id，否则同一任务会同时挂在两条队列上
            valid = [t for t in task_ids
                     if t in own and any(x["id"] == t for x in self.tasks)]
            rest = [x for x in q["taskIds"] if x not in valid]
            q["taskIds"] = valid + rest
            self._save()
        return {"ok": True, "order": q["taskIds"]}

    # ── 任务管理 ────────────────────────────────────────────────────
    def add_task(self, *, queue_id: str, name: str, model_id: str,
                 images: list[dict[str, Any]], params: dict[str, Any] | None = None,
                 decoder: dict[str, Any] | None = None,
                 batch_size: int | None = None) -> dict[str, Any]:
        with self.lock:
            q = self.get_queue(queue_id) or self.queues[0]
            model = self.registry.get(model_id)
            if not model:
                raise ValueError(f"未知模型：{model_id}")
            if not model.get("enabled", True):
                raise ValueError(f"模型 {model['label']} 已禁用")
            if not images:
                raise ValueError("任务至少包含一张图片")
            runtime = merge_runtime(model, params, decoder)
            bs = int(batch_size or q["batchSize"])
            bs = max(1, min(64, bs))
            # v1.1：旧版用 len(tasks)+1，删过任务后会出现重复的「队列批次」，
            # 历史按批次排序时无法区分先后。
            batch_no = max([int(x.get("queueBatch", 0) or 0)
                            for x in self.tasks] or [0]) + 1
            tid = uid("t")
            items = []
            for i, im in enumerate(images):
                path = str(im.get("path") or "").strip()
                raw = im.get("dataUrl")
                if raw:
                    import base64
                    saved = self.store.save_upload(uid("img"),
                                                   str(im.get("name") or f"image_{i+1}.png"),
                                                   base64.b64decode(
                                                       str(raw).split(",", 1)[-1]))
                    path = saved["path"]
                if not path or not Path(path).is_file():
                    raise FileNotFoundError(f"第 {i+1} 张图片不可用：{path or im.get('name')}")
                items.append({"id": uid("i"), "name": str(im.get("name") or
                              Path(path).name), "sourcePath": path,
                              "status": "pending", "text": "", "raw": "",
                              "tags": [], "rating": {}, "error": "",
                              "batchIndex": i // bs, "index": i})
            task = {
                "id": tid, "queueId": q["id"], "queueName": q["name"],
                "queueBatch": batch_no, "name": (name or f"任务 {batch_no}").strip()[:80],
                "modelId": model["id"], "modelName": model["label"],
                "adapter": model["adapter"], "repoId": model.get("repoId", ""),
                "modelSnapshot": runtime, "params": runtime["params"],
                "decoder": runtime["decoder"], "batchSize": bs,
                "status": "queued", "items": items, "progress": 0,
                "total": len(items), "completed": 0, "failed": 0,
                "createdAt": now(), "startedAt": "", "finishedAt": "",
                "note": "", "elapsedMs": 0,
            }
            self.tasks.append(task)
            q["taskIds"].append(tid)
            self._save()
        self.diag(f"任务入队：{task['name']} · {len(items)} 张 · "
                  f"{model['label']} · batch={bs}")
        self._wake.set()
        return task

    def get_task(self, tid: str) -> dict[str, Any] | None:
        return next((t for t in self.tasks if t["id"] == tid), None)

    def update_task(self, tid: str, patch: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            t = self.get_task(tid)
            if not t:
                raise KeyError(tid)
            allowed = {"name", "batchSize", "status", "note"}
            for k, v in patch.items():
                if k not in allowed:
                    continue
                # v1.1：任意字符串 status 会让 _next_task 永远找不到该任务
                if k == "status":
                    if v not in ("queued", "paused", "canceled", "failed", "completed"):
                        raise ValueError(f"非法任务状态：{v}")
                t[k] = v
            if "batchSize" in patch:
                bs = max(1, min(64, int(patch["batchSize"])))
                t["batchSize"] = bs
                for it in t["items"]:
                    it["batchIndex"] = it["index"] // bs
            self._save()
        self._wake.set()
        return t

    def cancel_task(self, tid: str) -> dict[str, Any]:
        with self.lock:
            t = self.get_task(tid)
            if not t:
                raise KeyError(tid)
            if t["status"] in TERMINAL:
                return {"ok": False, "reason": "任务已结束"}
            t["status"] = "canceled"
            # v1.1：旧版只把 pending 改 canceled，正在跑的批次的 running 项
            # 永远留在 running；任务最终被重新排回 queued 又无人处理，卡死循环。
            for it in t["items"]:
                if it["status"] in ("pending", "running"):
                    it["status"] = "canceled"
                    it.setdefault("error", "任务已取消")
            t["completed"] = sum(1 for x in t["items"] if x["status"] == "completed")
            t["failed"] = sum(1 for x in t["items"] if x["status"] == "failed")
            t["progress"] = round(100 * sum(
                1 for x in t["items"] if x["status"] in
                ("completed", "failed", "canceled")) / max(1, t["total"]))
            t["finishedAt"] = now()
            self.store.save_task(t)
            self._save()
        self.diag(f"任务已取消：{t['name']}")
        return {"ok": True, "task": t}

    def retry_task(self, tid: str, only_failed: bool = True) -> dict[str, Any]:
        with self.lock:
            t = self.get_task(tid)
            if not t:
                raise KeyError(tid)
            n = 0
            for it in t["items"]:
                if (not only_failed) or it["status"] in ("failed", "canceled"):
                    it.update({"status": "pending", "error": "", "text": "",
                               "raw": "", "tags": [], "rating": {}})
                    n += 1
            if not n:
                return {"ok": False, "reason": "没有可重试的图片"}
            t.update({"status": "queued", "finishedAt": "", "note": "",
                      "completed": sum(1 for x in t["items"]
                                       if x["status"] == "completed"),
                      "failed": 0})
            self._save()
        self.diag(f"重试任务 {t['name']}：{n} 张图片重新入队")
        self._wake.set()
        return {"ok": True, "retried": n, "task": t}

    def delete_task(self, tid: str, with_history: bool = False) -> dict[str, Any]:
        with self.lock:
            t = self.get_task(tid)
            if not t:
                raise KeyError(tid)
            self.tasks = [x for x in self.tasks if x["id"] != tid]
            for q in self.queues:
                q["taskIds"] = [x for x in q["taskIds"] if x != tid]
            removed = 0
            if with_history:
                removed = self.store.delete_task(tid)
            self._save()
        return {"ok": True, "removedHistory": removed}

    def clear_completed(self, with_history: bool = False) -> dict[str, Any]:
        with self.lock:
            ids = [t["id"] for t in self.tasks if t["status"] in TERMINAL]
            self.tasks = [t for t in self.tasks if t["id"] not in ids]
            for q in self.queues:
                q["taskIds"] = [x for x in q["taskIds"] if x not in ids]
            n = 0
            if with_history:
                for tid in ids:
                    n += self.store.delete_task(tid)
            self._save()
        return {"removedTasks": len(ids), "removedHistory": n}

    # ── 调度 ────────────────────────────────────────────────────────
    def start(self) -> None:
        if not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        with self.lock:
            ws = list(self.workers.values())
            self.workers.clear()
        for w in ws:
            w.stop()

    def _next_task(self) -> dict[str, Any] | None:
        for q in self.queues:
            if q.get("status") != "running":
                continue
            for tid in q.get("taskIds", []):
                t = self.get_task(tid)
                if t and t["status"] == "queued":
                    return t
        return None

    def _recover_stale(self) -> None:
        """v1.1：调度线程异常或进程被强杀后，running 任务可能永远没人再碰。"""
        # v1.2.3：以「最近心跳」而非「任务开始时间」判定僵死。旧版 grace 是
        # load+infer+60（约 21 分钟），一个合法的长任务跑到一半、worker 还活着
        # 也可能被误判并重新入队，导致重复推理。
        grace = float(self.settings.get("inferTimeoutSec", 900)) + 90
        changed = False
        with self.lock:
            stamp = datetime.now().astimezone().timestamp()
            for t in self.tasks:
                if t.get("status") not in ("running", "loading"):
                    continue
                last = 0.0
                for key in ("heartbeatAt", "startedAt"):
                    try:
                        last = datetime.fromisoformat(
                            str(t.get(key) or "")).timestamp()
                        break
                    except Exception:
                        continue
                w = self.workers.get(t.get("modelId", ""))
                alive = bool(w and w.proc and w.proc.poll() is None)
                if alive and last and stamp - last < grace:
                    continue
                t["status"] = "queued"
                t["note"] = "调度看门狗：任务异常中断，已自动回到队列"
                for it in t.get("items") or []:
                    if it.get("status") == "running":
                        it["status"] = "pending"
                changed = True
                self.diag(f"任务 {t['name']} 自动回到队列（running 超时 / worker 已退出）")
            if changed:
                self._save()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                t = self._next_task()
                if not t:
                    self._recover_stale()
                    self._wake.wait(timeout=1.0)
                    self._wake.clear()
                    continue
                self._run_task(t["id"])
            except Exception as e:
                self.diag(f"调度循环异常：{type(e).__name__}: {e}")
                self.diag(traceback.format_exc()[-500:])
                time.sleep(0.5)

    def _worker_for(self, model: dict[str, Any]) -> Worker:
        key = model["id"]
        # v1.1.2：环境变量/旧工程 env 目录变化也要触发重建，否则换了
        # 解释器仍复用旧进程，看起来像「配置没生效」。
        probe = Worker(model, self.worker_file, proxy=self.proxy, hf=self.hf)
        proxy_sig = tuple(sorted((k, str(v)) for k, v in self.proxy.items()))
        hf_sig = tuple(sorted((k, str(v)) for k, v in self.hf.items()
                              if k != "token"))  # token 变动也用 (有/无) 参与
        hf_sig += (("hasToken", bool(self.hf.get("token"))),)
        fp = (worker_fingerprint(model) + (probe.resolve_python()[0],)
              + (proxy_sig, hf_sig))
        with self.lock:
            w = self.workers.get(key)
            # v1.1：只按 id 复用会让「改了 repoId / revision / python / processor」
            # 仍然跑旧 worker；这里比较启动时固化的配置指纹。
            if w and w.fingerprint != fp:
                self.diag(f"模型 {key} 配置已变化，卸载旧 worker 后重建")
                w.stop()
                self.workers.pop(key, None)
                w = None
            if not w:
                w = Worker(model, self.worker_file, on_diag=self.diag,
                           proxy=self.proxy, hf=self.hf)
                w.fingerprint = fp
                self.workers[key] = w
                # settings.exclusiveWorker 默认 True 但旧版从未使用：
                # 8GB 显存下切换模型必须先释放上一个大模型，否则必然 OOM。
                if bool(self.settings.get("exclusiveWorker", True)) and \
                        model.get("adapter") not in ("wd14", "mock", "rest"):
                    for other_id, other in list(self.workers.items()):
                        if other_id != key and other.model.get("adapter") not in \
                                ("wd14", "mock", "rest"):
                            other.stop()
                            self.workers.pop(other_id, None)
                            self.diag(f"显存互斥：已卸载 {other_id} 的 worker")
        return w

    def _run_task(self, tid: str) -> None:
        with self.lock:
            t = self.get_task(tid)
            if not t or t["status"] != "queued":
                return
            t["status"] = "running"
            t["startedAt"] = now()
            # v1.2.3：串行调度时「推理中 0%」可能只是首次加载 2B/8B 权重，
            # 给界面一个阶段文字，并用心跳时间区分「真在跑」与「僵死」。
            t["phase"] = "加载模型 / 准备 worker"
            t["heartbeatAt"] = now()
            self._save()
        self.diag(f"开始执行：{t['name']}")
        t0 = time.perf_counter()
        model = t["modelSnapshot"]
        try:
            w = self._worker_for(model)
            w.request({"op": "load"}, timeout=float(
                self.settings.get("loadTimeoutSec", 300)))
        except Exception as e:
            self._fail_task(tid, f"模型加载失败：{e}")
            return

        groups: dict[int, list[dict[str, Any]]] = {}
        for it in t["items"]:
            if it["status"] == "pending":
                groups.setdefault(int(it.get("batchIndex", 0)), []).append(it)
        for bi in sorted(groups):
            if self._stop.is_set():
                break
            with self.lock:
                cur = self.get_task(tid)
                if not cur or cur["status"] == "canceled":
                    break
                batch = [x for x in groups[bi] if x["status"] == "pending"]
            if not batch:
                continue
            self._run_batch(tid, bi, batch, model, w)

        with self.lock:
            t = self.get_task(tid)
            if not t:
                return
            if t["status"] not in ("canceled", "failed"):
                done = sum(1 for x in t["items"]
                           if x["status"] in ("completed", "failed", "canceled"))
                if done >= t["total"]:
                    # v1.1：旧版三元表达式两分支都返回 completed；
                    # 全失败也标「已完成」，界面只能靠 note 判断。
                    if t["completed"] == 0:
                        t["status"] = "failed"
                        t["note"] = (t.get("note") or "全部图片推理失败").strip()
                    else:
                        t["status"] = "completed"
                        if t["failed"]:
                            t["note"] = f"部分失败 {t['failed']} 张，可用「重试失败项」补跑"
                    t["finishedAt"] = now()
                else:
                    t["status"] = "queued"
            t["elapsedMs"] = round((time.perf_counter() - t0) * 1000)
            t["progress"] = round(100 * sum(
                1 for x in t["items"] if x["status"] in
                ("completed", "failed", "canceled")) / max(1, t["total"]))
            t["phase"] = ""
            t["heartbeatAt"] = now()
            self.store.save_task(t)
            self._save()
        self.diag(f"任务结束：{t['name']} · 成功 {t['completed']}/{t['total']} · "
                  f"失败 {t['failed']} · {t['elapsedMs']}ms")

    def _run_batch(self, tid: str, bi: int, batch: list[dict[str, Any]],
                   model: dict[str, Any], w: Worker) -> None:
        with self.lock:
            t = self.get_task(tid)
            if not t:
                return
            for it in batch:
                cur = next((x for x in t["items"] if x["id"] == it["id"]), None)
                if cur:
                    cur["status"] = "running"
            t["phase"] = f"批次 {bi+1} 推理中（{len(batch)} 张）"
            t["heartbeatAt"] = now()
            self._save()
        self.diag(f"批次 {bi+1}：{len(batch)} 张 → {model['label']}")
        paths = [it["sourcePath"] for it in batch]
        try:
            resp = w.request({"op": "infer_batch", "paths": paths,
                              "params": model.get("params") or {},
                              "decoder": model.get("decoder") or {}},
                             timeout=float(self.settings.get("inferTimeoutSec", 900)))
            results = resp.get("results") or []
            if len(results) != len(batch):
                raise RuntimeError(
                    f"worker 返回 {len(results)} 条结果，期望 {len(batch)} 条")
        except Exception as e:
            self.diag(f"批次 {bi+1} 失败：{e}")
            w.stop()
            for it in batch:
                self._finish_item(tid, it, ok=False, error=str(e))
            return
        for it, r in zip(batch, results):
            self._finish_item(tid, it, ok=True, result=r, batch_index=bi)

    def _finish_item(self, tid: str, it: dict[str, Any], *, ok: bool,
                     result: dict[str, Any] | None = None,
                     error: str = "", batch_index: int | None = None) -> None:
        with self.lock:
            t = self.get_task(tid)
            if not t:
                return
            cur = next((x for x in t["items"] if x["id"] == it["id"]), None)
            if not cur:
                return
            # v1.1：批次在飞行途中被取消时，迟到的结果不能把 canceled 改回 completed
            if t["status"] == "canceled" or cur["status"] == "canceled":
                return
            bi = batch_index if batch_index is not None else cur.get("batchIndex", 0)
            finished = now()
            try:
                image_path = self.store.copy_image(tid, cur["id"],
                                                   cur["sourcePath"])
            except Exception as e:
                # v1.1：磁盘/权限异常不该让整批结果的文本丢失
                image_path = ""
                self.diag(f"原图副本保存失败（结果仍保留）：{e}")
            record = {
                "id": cur["id"], "taskId": tid, "taskName": t["name"],
                "queueId": t["queueId"], "queueName": t["queueName"],
                "queueBatch": t["queueBatch"], "batchIndex": bi,
                "name": cur["name"], "sourcePath": cur["sourcePath"],
                "imagePath": image_path,
                "status": "completed" if ok else "failed",
                "text": (result or {}).get("text", ""),
                "raw": (result or {}).get("raw", ""),
                "tags": (result or {}).get("tags", []),
                "rating": (result or {}).get("rating", {}),
                "elapsedMs": (result or {}).get("elapsedMs", 0),
                "peakVramMb": (result or {}).get("peakVramMb", 0),
                "error": error or (result or {}).get("error", ""),
                "modelId": t["modelId"], "modelName": t["modelName"],
                "adapter": t["adapter"], "repoId": t.get("repoId", ""),
                "modelSnapshot": t["modelSnapshot"],
                "params": t["params"], "decoder": t["decoder"],
                "batchSize": t["batchSize"],
                "createdAt": t["createdAt"], "addedAt": t["createdAt"],
                "startedAt": t["startedAt"], "finishedAt": finished,
                "python": "",
            }
            cur.update({"status": record["status"], "text": record["text"],
                        "raw": record["raw"], "tags": record["tags"],
                        "rating": record["rating"], "error": record["error"],
                        "finishedAt": finished, "batchIndex": bi})
            t["completed"] = sum(1 for x in t["items"] if x["status"] == "completed")
            t["failed"] = sum(1 for x in t["items"] if x["status"] == "failed")
            t["progress"] = round(100 * (t["completed"] + t["failed"]) /
                                  max(1, t["total"]))
            t["heartbeatAt"] = now()      # 长批次逐图续心跳
            self.store.save_item(tid, record)
            self.store.save_task(t)
            self._save()

    def _fail_task(self, tid: str, msg: str) -> None:
        with self.lock:
            t = self.get_task(tid)
            if not t:
                return
            t["status"] = "failed"
            t["note"] = msg
            for it in t["items"]:
                if it["status"] in ("pending", "running"):
                    it["status"] = "failed"
                    it["error"] = msg
            t["completed"] = sum(1 for x in t["items"] if x["status"] == "completed")
            t["failed"] = sum(1 for x in t["items"] if x["status"] == "failed")
            t["progress"] = round(100 * sum(
                1 for x in t["items"] if x["status"] in
                ("completed", "failed", "canceled")) / max(1, t["total"]))
            t["finishedAt"] = now()
            t["phase"] = ""
            t["heartbeatAt"] = now()
            self.store.save_task(t)
            self._save()
        self.diag(f"任务失败：{t['name']} · {msg}")

    def unload_model(self, mid: str) -> bool:
        with self.lock:
            w = self.workers.pop(mid, None)
        if w:
            w.stop()
            self.diag(f"已卸载 worker：{mid}")
            return True
        return False
