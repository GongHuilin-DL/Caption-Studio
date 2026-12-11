#!/usr/bin/env python3
"""影境 Caption Studio · 一键回归（Python unittest + 3 组 Node 测试）。"""
from __future__ import annotations

import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    print("=" * 64)
    print(" 影境 Caption Studio · 全量回归")
    print("=" * 64)
    suite = unittest.defaultTestLoader.discover(
        str(ROOT / "tests"), pattern="test_*.py", top_level_dir=str(ROOT))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    py_ok = result.wasSuccessful()
    print(f"\nPython: run={result.testsRun}  failures={len(result.failures)}  "
          f"errors={len(result.errors)}  skipped={len(result.skipped)}")

    node = shutil.which("node")
    js_ok = True
    for name in ("test_core.js", "test_theme.js"):
        if not node:
            print(f"\nSKIP: 未找到 node，跳过 {name}")
            continue
        r = subprocess.run([node, str(ROOT / "tests" / name)],
                           cwd=ROOT, capture_output=True, text=True)
        print("\n" + r.stdout.rstrip())
        if r.stderr.strip():
            print(r.stderr.rstrip())
        js_ok = js_ok and r.returncode == 0

    print("\n" + "=" * 64)
    if py_ok and js_ok:
        print("ALL CHECKS PASSED")
        return 0
    print("SOME CHECKS FAILED")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
