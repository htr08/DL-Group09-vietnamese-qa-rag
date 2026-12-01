#!/usr/bin/env python3
"""Log XLM-R native-subword Dev evaluation to a dedicated W&B run."""

import argparse
import hashlib
import json
import math
from pathlib import Path


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def flatten_metrics(value, prefix=""):
    result = {}

    if isinstance(value, dict):
        for key, item in value.items():
            name = f"{prefix}/{key}" if prefix else str(key)
            result.update(flatten_metrics(item, name))

    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isfinite(float(value)):
            result[prefix] = float(value)

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--entity", default="nhom09-vi-qa-rag")
    parser.add_argument("--project", default="vi-qa-rag")
    parser.add_argument("--name", default="xlmr-subword-dev-evaluation")
    args = parser.parse_args()

    summary_path = Path(args.summary)
    predictions_path = Path(args.predictions)

    assert summary_path.is_file()
    assert predictions_path.is_file()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    metrics = flatten_metrics(summary)

    if not metrics:
        raise RuntimeError("No numeric metrics found in summary.json")

    import wandb

    run = wandb.init(
        entity=args.entity,
        project=args.project,
        group=args.group,
        job_type="evaluation",
        name=args.name,
        config={
            "evaluation_split": "dev",
            "summary_sha256": file_sha256(summary_path),
            "predictions_sha256": file_sha256(predictions_path)
        }
    )

    run.log(metrics)

    metadata = {
        "id": run.id,
        "name": run.name,
        "url": run.url,
        "group": args.group,
        "job_type": "evaluation",
        "summary_sha256": file_sha256(summary_path),
        "predictions_sha256": file_sha256(predictions_path),
        "metrics_logged": sorted(metrics.keys())
    }

    run.finish()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8"
    )

    print("PASS: W&B evaluation logged")
    print("RUN ID:", metadata["id"])
    print("RUN URL:", metadata["url"])
    print("OUTPUT:", output)


if __name__ == "__main__":
    main()
