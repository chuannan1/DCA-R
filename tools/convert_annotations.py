"""Convert existing train/val/test annotation paths without changing their splits or labels."""
from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath, PureWindowsPath


def relative_video(value, source_root):
    windows = PureWindowsPath(value).is_absolute()
    path_type = PureWindowsPath if windows else PurePosixPath
    path = path_type(value)
    if path.is_absolute():
        root = path_type(source_root)
        if not root.is_absolute():
            raise ValueError("--source-root must be absolute for absolute input paths")
        try:
            path = path.relative_to(root)
        except ValueError as error:
            raise ValueError(f"path is outside --source-root: {value}") from error
    text = path.as_posix().replace("\\", "/")
    relative = PurePosixPath(text)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError(f"invalid relative frame directory: {value}")
    return relative.as_posix()


def convert(input_dir, output_dir, source_root):
    converted = {}
    for split in ("train", "val", "test"):
        target = output_dir / f"{split}.txt"
        if target.exists():
            raise FileExistsError(f"preserve existing annotation: {target}")
        rows = []
        for index, line in enumerate((input_dir / f"{split}.txt").read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            fields = line.rsplit(maxsplit=2)
            if len(fields) != 3:
                raise ValueError(f"{split}:{index}: expected frame_directory frame_count label")
            directory, frames, label = fields
            if int(frames) < 1 or int(label) < 0:
                raise ValueError(f"{split}:{index}: invalid frame count or label")
            rows.append(f"{relative_video(directory, source_root)} {int(frames)} {int(label)}")
        if not rows:
            raise ValueError(f"{split}: empty annotations")
        converted[split] = rows
    # 三个 split 全部解析成功后再创建新文件；不移动帧、不重排视频、不重新编号类别。
    output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in converted.items():
        with (output_dir / f"{split}.txt").open("x", encoding="utf-8", newline="\n") as stream:
            stream.write("\n".join(rows) + "\n")
    return {split: len(rows) for split, rows in converted.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-root", required=True, help="original root prefix, which need not exist on this machine")
    args = parser.parse_args()
    print(convert(args.input_dir, args.output_dir, args.source_root))


if __name__ == "__main__":
    main()
