#!/usr/bin/env python3
"""测试用 echo worker：实现与主 worker 完全相同的行协议，但不需要任何模型依赖。

会把收到的 paths 数量、params、decoder 回显到每条结果里，用于验证
「模型参数 / 解码参数 / batch 切分」确实穿过进程边界送到了推理端。
"""
import json
import sys


def main():
    cfg = json.loads(sys.argv[sys.argv.index("--config-json") + 1]) \
        if "--config-json" in sys.argv else {}
    sys.stdout.write(json.dumps({"ok": True, "ready": True,
                                 "model": cfg.get("id", ""),
                                 "adapter": "echo"}, ensure_ascii=True) + "\n")
    sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        op = req.get("op")
        if op == "load":
            out = {"ok": True, "loaded": True}
        elif op == "health":
            out = {"ok": True, "loaded": True}
        elif op == "infer_batch":
            paths = req.get("paths") or []
            p, d = req.get("params") or {}, req.get("decoder") or {}
            out = {"ok": True, "batch": len(paths), "elapsedMs": 1,
                   "results": [{"text": f"ECHO {i+1}/{len(paths)} "
                                        f"maxNewTokens={p.get('maxNewTokens')} "
                                        f"strategy={d.get('strategy')} "
                                        f"temperature={d.get('temperature')}",
                                "raw": "", "tags": [], "rating": {},
                                "elapsedMs": 1, "peakVramMb": 0}
                               for i in range(len(paths))]}
        elif op == "unload":
            sys.stdout.write(json.dumps({"ok": True, "unloaded": True}) + "\n")
            sys.stdout.flush()
            break
        else:
            out = {"ok": False, "error": f"unknown op {op}"}
        sys.stdout.write(json.dumps(out, ensure_ascii=True) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
