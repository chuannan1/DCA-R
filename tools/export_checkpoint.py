"""Export selected training weights for direct evaluation on another machine."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dcar.config import validate_config
from dcar.data import load_class_texts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="your own selected best.pt or historical best_model.tar")
    parser.add_argument("--config", required=True, type=Path, help="matching public preset")
    parser.add_argument("--class-texts", type=Path)
    parser.add_argument("--source-run", type=Path, help="historical training run.json; not a test result")
    parser.add_argument("--source-complete", type=Path, help="train-complete.json; inferred from checkpoint/run directory by default")
    parser.add_argument("--output", required=True, type=Path, help="new inference .pt file; also writes .pt.json metadata")
    args = parser.parse_args(argv)
    config = validate_config(json.loads(args.config.read_text(encoding="utf-8")))
    text_path = args.class_texts or args.config.parent / config["data"]["class_texts"]
    texts = load_class_texts(text_path, config)
    from dcar.checkpoint import export_checkpoint
    report = export_checkpoint(args.checkpoint, config, texts, args.output,
                               source_run=args.source_run, source_complete=args.source_complete)
    print(json.dumps(dict(output=str(args.output), metadata=str(args.output) + ".json",
                         sha256=report["checkpoint_sha256"], training=report["training"]), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
