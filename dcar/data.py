"""Portable frame annotations and label-aligned action names."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path, PureWindowsPath


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def read_rows(annotation_file: Path, data_root: Path | None):
    """路径中的空格通过从右侧解析 frame_count/label 保留。"""
    data_root = Path(data_root or ".").resolve()
    rows = []
    for index, line in enumerate(Path(annotation_file).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.rsplit(maxsplit=2)
        if len(parts) != 3:
            raise ValueError(f"{annotation_file}:{index}: expected frame_directory frame_count label")
        raw_path, frames, label = parts
        try:
            frames, label = int(frames), int(label)
        except ValueError as error:
            raise ValueError(f"{annotation_file}:{index}: frame_count and label must be integers") from error
        if frames < 1 or label < 0:
            raise ValueError(f"{annotation_file}:{index}: invalid frame_count or label")
        path = Path(raw_path)
        if PureWindowsPath(raw_path).is_absolute() and not path.is_absolute():
            raise ValueError("Windows absolute paths cannot be read on this system; convert annotations to relative paths first")
        if not path.is_absolute():
            path = data_root / raw_path.replace("\\", "/")
        path = path.resolve()
        if not path.is_relative_to(data_root):
            raise ValueError(f"frame directory must be within --data-root: {path}; convert old annotations explicitly")
        rows.append([str(path), frames, label])
    if not rows:
        raise ValueError(f"empty annotations: {annotation_file}")
    return rows


def load_class_texts(path: Path, config: dict):
    texts = json.loads(path.read_text(encoding="utf-8"))
    if texts.get("dataset") != config["protocol"]["dataset"]:
        raise ValueError("class-text mapping belongs to a different dataset")
    if texts.get("prompt_prefix") != "a photo of action about ":
        raise ValueError("use the TaskAdapter prompt prefix from the preset")
    classes = texts["classes"]
    if [row["label"] for row in classes] != list(range(len(classes))):
        raise ValueError("class-text labels must be contiguous, unique and sorted from zero")
    names = [row["name"] for row in classes]
    if any(not isinstance(name, str) or not name.strip() for name in names) or len(set(names)) != len(names):
        raise ValueError("class names must be nonempty and unique")
    if dict(Counter(row["split"] for row in classes)) != config["data"]["split_classes"]:
        raise ValueError("class-text split sizes do not match the experiment configuration")
    return texts


def inspect_data(args, config, *, check_frames=False, splits=("train", "val", "test")):
    texts = load_class_texts(args.class_texts, config)
    minimum = config["protocol"]["n_shot"] + config["protocol"]["n_query"]
    records, seen = {}, set()
    if not splits or len(set(splits)) != len(splits) or any(split not in ("train", "val", "test") for split in splits):
        raise ValueError("invalid data splits")
    for split in splits:
        rows = read_rows(args.annotations_root / f"{split}.txt", args.data_root)
        counts = Counter(row[2] for row in rows)
        expected = {row["label"] for row in texts["classes"] if row["split"] == split}
        if set(counts) != expected or any(count < minimum for count in counts.values()):
            raise ValueError(f"{split}: labels must match class_texts and every class needs at least {minimum} videos")
        portable = []
        for directory, frames, label in rows:
            path = Path(directory)
            if not path.is_dir():
                raise FileNotFoundError(path)
            ident = path.relative_to(args.data_root).as_posix()
            if ident in seen:
                raise ValueError(f"duplicate video within or across splits: {ident}")
            seen.add(ident)
            # 常规检查首尾帧；显式 --check-frames 才遍历全部帧，避免默认产生海量文件查询。
            for number in (range(1, frames + 1) if check_frames else {1, frames}):
                frame = path / config["data"]["image_template"].format(number)
                if not frame.is_file():
                    raise FileNotFoundError(frame)
            portable.append([ident, frames, label])
        # 保留原标注行顺序；根路径移动不改变指纹，但视频顺序/标签/帧数变化会改变。
        records[split] = dict(videos=len(rows), classes=sorted(counts), rows_sha256=json_hash(portable))
    binding = dict(splits=records, class_texts_sha256=json_hash(texts), image_template=config["data"]["image_template"])
    return texts, dict(binding=binding, fingerprint=json_hash(binding))


def make_loader(args, config, split, episodes, *, augment):
    import torch
    from dcar.episodic import SetDataset, TransformLoader, EpisodicBatchSampler

    protocol = config["protocol"]
    transform = TransformLoader(protocol["image_size"]).get_composed_transform(augment)
    dataset = SetDataset(args.annotations_root / f"{split}.txt", protocol["n_shot"] + protocol["n_query"],
                         transform, random_select=augment, num_segments=protocol["frames"],
                         return_metadata=True, data_root=args.data_root, image_tmpl=config["data"]["image_template"])
    sampler = EpisodicBatchSampler(len(dataset), protocol["n_way"], episodes)
    return torch.utils.data.DataLoader(dataset, batch_sampler=sampler, num_workers=args.workers, pin_memory=True)


def episode_identity(batch, protocol, data_root):
    """解开两层 DataLoader collate；路径存相对形式，支持换机器后逐任务核验。"""
    label, meta = batch[1], batch[2]
    way, per_class, frames = protocol["n_way"], protocol["n_shot"] + protocol["n_query"], protocol["frames"]
    ids, lengths, videos = meta["frame_ids"], meta["num_frames"], meta["video"]
    if tuple(ids.shape) != (way, per_class, frames) or tuple(lengths.shape) != (way, per_class):
        raise ValueError("invalid collated frame metadata")
    if len(videos) != per_class or any(len(row) != way for row in videos):
        raise ValueError("invalid collated video paths")
    support, query = [], []
    for class_index in range(way):
        for video_index in range(per_class):
            selected = [int(index) for index in ids[class_index, video_index].tolist()]
            frame_count = int(lengths[class_index, video_index])
            if any(index < 1 or index > frame_count for index in selected):
                raise ValueError("selected frame is outside its source video")
            item = dict(video=Path(videos[video_index][class_index]).resolve().relative_to(data_root).as_posix(),
                        frame_ids=selected, num_frames=frame_count)
            (support if video_index < protocol["n_shot"] else query).append(item)
    return dict(classes=[int(value) for value in label[:, 0].tolist()], support=support, query=query)
