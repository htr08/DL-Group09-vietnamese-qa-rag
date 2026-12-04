#!/usr/bin/env python3
"""Log one XLM-R Dev evaluation, with an artifact unique to this run."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--summary", required=True, type=Path)
    p.add_argument("--predictions", required=True, type=Path)
    p.add_argument("--group", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--entity", default="nhom09-vi-qa-rag")
    p.add_argument("--project", default="vi-qa-rag")
    p.add_argument("--name", default="xlmr-subword-dev-evaluation")
    p.add_argument("--config", type=Path)
    p.add_argument("--extra", type=Path, action="append", default=[])
    args = p.parse_args()
    if not args.group.startswith("A_QA_XLMR_SUBWORD_FIX_"):
        raise ValueError("Use a unique rerun group, not the historical group")
    if args.output.exists():
        raise FileExistsError("Evaluation run record already exists: " + str(args.output))
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    predictions = [json.loads(line) for line in args.predictions.read_text(encoding="utf-8").splitlines() if line.strip()]
    if summary["dev_questions"] != len(predictions) or len(predictions) != len({r["id"] for r in predictions}):
        raise ValueError("Prediction count or IDs mismatch")
    tuned = summary["tuned_on_dev"]
    metrics = {"dev_em_tuned": tuned["em"], "dev_f1_tuned": tuned["f1"], "null_threshold": tuned["null_threshold"]}
    if not all(math.isfinite(float(x)) for x in metrics.values()):
        raise ValueError("Non-finite metric")
    config = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    config.update(evaluation_split="dev", summary_sha256=sha(args.summary), predictions_sha256=sha(args.predictions))
    files = [args.summary, args.predictions, *args.extra]
    if len({f.name for f in files}) != len(files):
        raise ValueError("Duplicate artifact names")
    if not all(f.is_file() for f in files):
        raise FileNotFoundError("Missing artifact input")
    import wandb
    with wandb.init(entity=args.entity, project=args.project, group=args.group,
                    job_type="evaluation", name=args.name, config=config) as run:
        run.log(metrics)
        artifact_name = "A_xlmr_subword_seed12_evidence_" + run.id
        artifact = wandb.Artifact(artifact_name, type="experiment-evidence")
        for f in files:
            artifact.add_file(str(f), name=f.name)
        run.log_artifact(artifact).wait()
        record = {"id": run.id, "name": run.name, "url": run.url,
                  "group": args.group, "job_type": "evaluation", "artifact": artifact_name,
                  "summary_sha256": config["summary_sha256"], "predictions_sha256": config["predictions_sha256"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes((json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print("Evaluation run:", record["id"], record["url"])


if __name__ == "__main__":
    main()
