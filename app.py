#!/usr/bin/env python3
r"""影境 Caption Studio · 本地图像反推工作台

启动：
    python app.py
    python app.py --port 9000 --data-dir "H:\caption-data"
    python app.py --add-mock-model     # 追加一个演示模型（无需任何依赖/权重）

零第三方依赖：后端仅 Python 3.9+ 标准库；前端原生 HTML/CSS/JS。
真实反推模型在各自 conda env 的独立 worker 里按需加载。
"""
from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.http_server import create_server  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="影境 Caption Studio · 本地图像反推工作台")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--data-dir", default="", help="任务/记录/原图保存目录（默认 ./data）")
    ap.add_argument("--config-dir", default="", help="设置与自定义模型目录（默认 ./config）")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--add-mock-model", action="store_true",
                    help="追加一个无需依赖的演示模型，便于先跑通队列")
    args = ap.parse_args()

    try:
        httpd, app = create_server(
            args.host, args.port,
            data_dir=args.data_dir or None,
            config_dir=args.config_dir or None)
    except OSError as e:
        print(f"[错误] 无法在 {args.host}:{args.port} 启动：{e}")
        print("       换端口再试：python app.py --port 9000")
        return 1

    if args.add_mock_model:
        try:
            from server.models import schema_defaults, DECODER_SCHEMA
            app.registry.add({
                "id": "demo-mock", "label": "演示模型（无需权重）",
                "adapter": "mock", "repoId": "", "enabled": True,
                "paramsSchema": [], "params": {},
                "decoder": schema_defaults(DECODER_SCHEMA),
                "note": "用于验证队列、batch、历史与后处理全流程；不加载任何模型",
            })
            print("  演示模型已加入：demo-mock")
        except Exception as e:
            print(f"  演示模型跳过：{e}")

    url = f"http://{args.host}:{args.port}/"
    print("=" * 68)
    print("  影境 Caption Studio · 本地图像反推工作台")
    print("=" * 68)
    print(f"  打开地址 : {url}")
    print(f"  数据目录 : {app.store.root}")
    print(f"  设置文件 : {app.settings.file}")
    print(f"  内置模型 : {len(app.registry.list())} 个 · 队列 {len(app.engine.queues)} 个")
    print("  停止服务 : Ctrl+C")
    print("=" * 68)
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n正在停止…")
    finally:
        httpd.server_close()
        app.shutdown()
        print("状态与设置已保存。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
