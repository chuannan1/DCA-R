"""Portable DCA-R command-line entry point."""
from __future__ import annotations

import json
import os

from dcar.config import build_parser, describe, resolve


def main(argv=None):
    args = build_parser().parse_args(argv)
    config = resolve(args)
    if args.dry_run:
        print(json.dumps(describe(args, config), ensure_ascii=False, indent=2))
        return 0
    # 仅设置当前进程及其子进程的可见卡；必须在导入 torch/CLIP 前设置。
    os.environ["CUDA_VISIBLE_DEVICES"] = args.devices
    from dcar.engine import execute
    execute(args, config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
