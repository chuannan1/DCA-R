"""Summarize explicitly selected results across distinct training seeds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics


def summarize(paths):
    reports = [json.loads(Path(path).read_text(encoding="utf-8")) for path in paths]
    seeds, signature, rows = set(), None, []
    for path, report in zip(paths, reports):
        declaration = report["declaration"]
        if declaration["primary_readout"] != "fixed" or set(report["results"]) != {"fixed"}:
            raise ValueError("expected a single fixed-readout result")
        binding = declaration["binding"]
        seed = binding["training_seed"]
        if seed in seeds:
            raise ValueError(f"duplicate training seed {seed}; select exactly one test attempt per model")
        seeds.add(seed)
        current = (binding["config_sha256"], binding["data_fingerprint"], binding["source_sha256"],
                   declaration["episodes"], declaration["primary_readout"])
        if signature is not None and current != signature:
            raise ValueError("results use different configurations, data, source, episode counts or primary readouts")
        signature = current
        rows.append(dict(training_seed=seed, test_seed=declaration["test_seed"], file=str(path),
                         accuracy={name: result["accuracy"] for name, result in report["results"].items()}))
    if not rows:
        raise ValueError("at least one result is required")
    values = [row["accuracy"]["fixed"] for row in rows]
    aggregate = dict(fixed=dict(mean=statistics.mean(values), sample_sd=statistics.stdev(values) if len(values) > 1 else None))
    return dict(training_seeds=len(rows), primary_readout="fixed", runs=rows, aggregate=aggregate,
                interpretation="sample SD is across independently trained models; episode CI is a separate statistic")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.results), indent=2))


if __name__ == "__main__":
    main()
