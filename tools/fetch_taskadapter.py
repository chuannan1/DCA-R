"""Fetch the three pinned upstream Python files into an ignored local directory."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, help="copy from an existing checkout instead of downloading")
    parser.add_argument("--destination", type=Path, default=ROOT / ".vendor/task_adapter")
    args = parser.parse_args()
    lock = json.loads((ROOT / "taskadapter.lock.json").read_text(encoding="utf-8"))
    blobs = {}
    for name, expected in lock["files"].items():
        target = args.destination / name
        if target.exists():
            content = target.read_bytes()
            if hashlib.sha256(content).hexdigest() != expected:
                raise FileExistsError(f"preserve modified upstream file: {target}")
        elif args.source_dir is not None:
            content = (args.source_dir / name).read_bytes()
        else:
            url = f"https://raw.githubusercontent.com/bedman367/Task-Adapter/{lock['commit']}/{name}"
            with urlopen(Request(url, headers={"User-Agent": "DCA-R"}), timeout=30) as response:
                content = response.read()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"upstream SHA-256 mismatch: {name}")
        blobs[name] = content
    # 所有内容验证后再写入；已有且一致的文件保持不变，修改过的文件不会被覆盖。
    args.destination.mkdir(parents=True, exist_ok=True)
    for name, content in blobs.items():
        target = args.destination / name
        if not target.exists():
            with target.open("xb") as stream:
                stream.write(content)
    print(json.dumps({"repository": lock["repository"], "commit": lock["commit"], "directory": str(args.destination.resolve()), "files": len(blobs)}))


if __name__ == "__main__":
    main()
