import argparse
import hashlib
import json
import math
import subprocess
from dataclasses import asdict, is_dataclass
from pathlib import Path
import sys

# Add repository root to Python import path.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from src.metrics import bootstrap_ci
from src.qa_metrics import exact_match_score, f1_score


EXPECTED_GOLD_SHA256 = (
    "738c602183e11e718a736fe37595a43138e0b91dc6426b96bce084fa459b3568"
)

EXPECTED_PRED_SHA256 = (
    "004f6741dcea056962b2a7051396fecf86bd9a7f673116f64c9ca0e8d2ddaa7b"
)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def normalized_gold_hash(path):
    text = path.read_bytes().decode("utf-8")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return sha256_bytes(text.encode("utf-8"))


def read_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_no}: {exc}"
                )
    return rows


def unique_index(rows, name):
    result = {}
    for row in rows:
        if not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError(f"{name}: missing/invalid ID")

        qid = row["id"]
        if qid in result:
            raise ValueError(f"{name}: duplicate ID {qid}")

        result[qid] = row
    return result


def get_gold_answers(row):
    impossible = row.get("is_impossible")

    if not isinstance(impossible, bool):
        raise ValueError(
            f"Invalid is_impossible for {row['id']}: {impossible}"
        )

    if impossible:
        return [""], "impossible"

    answers = row.get("answers")
    if not isinstance(answers, dict):
        raise ValueError(f"Missing answers object: {row['id']}")

    texts = answers.get("text")
    if not isinstance(texts, list) or not texts:
        raise ValueError(f"Answerable question has no Gold text: {row['id']}")

    return [str(x) for x in texts], "answerable"


def result_value(result, aliases):
    if is_dataclass(result):
        data = asdict(result)
    elif hasattr(result, "_asdict"):
        data = result._asdict()
    elif hasattr(result, "__dict__"):
        data = vars(result)
    else:
        data = {}

    for name in aliases:
        if name in data:
            return float(data[name])
        if hasattr(result, name):
            return float(getattr(result, name))

    raise ValueError(
        f"Cannot find result field among {aliases}. Result={result}"
    )


def check_close(name, actual, expected, tolerance=1e-9):
    if not math.isclose(
        actual, expected, rel_tol=0.0, abs_tol=tolerance
    ):
        raise RuntimeError(
            f"{name} mismatch: actual={actual:.12f}, "
            f"expected={expected:.12f}"
        )
    print(f"PASS {name}: {actual:.10f}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--gold", required=True)
    parser.add_argument(
        "--predictions",
        default="docs/results/qa_v2/xlmr_subword/evaluation/dev_predictions.jsonl"
    )
    parser.add_argument(
        "--summary",
        default="docs/results/qa_v2/xlmr_subword/evaluation/summary.json"
    )
    parser.add_argument(
        "--output",
        default="docs/results/qa_v2/xlmr_subword/evaluation/bootstrap_ci.json"
    )
    parser.add_argument("--n-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    gold_path = Path(args.gold)
    pred_path = Path(args.predictions)
    summary_path = Path(args.summary)
    output_path = Path(args.output)

    for path in (gold_path, pred_path, summary_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    print("===== 1. VERIFY HASHES =====")

    gold_hash = normalized_gold_hash(gold_path)
    pred_hash = sha256_bytes(pred_path.read_bytes())
    summary_hash = sha256_bytes(summary_path.read_bytes())

    print("Gold SHA256:", gold_hash)
    print("Predictions SHA256:", pred_hash)

    if gold_hash != EXPECTED_GOLD_SHA256:
        raise RuntimeError("Gold SHA256 mismatch!")

    if pred_hash != EXPECTED_PRED_SHA256:
        raise RuntimeError("Predictions SHA256 mismatch!")

    print("PASS: Gold and predictions hashes")

    print("\n===== 2. LOAD DATA =====")

    gold_rows = read_jsonl(gold_path)
    pred_rows = read_jsonl(pred_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    gold_by_id = unique_index(gold_rows, "Gold")
    pred_by_id = unique_index(pred_rows, "Predictions")

    gold_ids = set(gold_by_id)
    pred_ids = set(pred_by_id)

    missing = gold_ids - pred_ids
    extra = pred_ids - gold_ids

    print("Gold:", len(gold_rows))
    print("Predictions:", len(pred_rows))
    print("Missing predictions:", len(missing))
    print("Extra predictions:", len(extra))

    if missing or extra:
        raise RuntimeError(
            f"ID mismatch. Missing={list(missing)[:5]}, "
            f"Extra={list(extra)[:5]}"
        )

    expected_n = summary["dev_questions"]
    if len(gold_rows) != expected_n:
        raise RuntimeError("Dev question count mismatch!")

    print("PASS: Exact ID alignment")

    print("\n===== 3. COMPUTE PER-QUESTION METRICS =====")

    em_scores = []
    f1_scores = []
    categories = {"answerable": [], "impossible": []}

    for qid, gold in gold_by_id.items():
        pred = pred_by_id[qid].get("prediction")

        if not isinstance(pred, str):
            raise ValueError(f"Invalid prediction for {qid}")

        gold_texts, category = get_gold_answers(gold)

        em = float(exact_match_score(pred, gold_texts))
        f1 = float(f1_score(pred, gold_texts))

        em_scores.append(em)
        f1_scores.append(f1)

        categories[category].append((em, f1))

    em_scores = np.asarray(em_scores, dtype=np.float64)
    f1_scores = np.asarray(f1_scores, dtype=np.float64)

    em_mean = float(em_scores.mean())
    f1_mean = float(f1_scores.mean())

    tuned = summary["tuned_on_dev"]

    check_close("Overall EM", em_mean, tuned["em"])
    check_close("Overall F1", f1_mean, tuned["f1"])

    print("\n===== 4. VERIFY PER-CATEGORY METRICS =====")

    for category, scores in categories.items():
        if not scores:
            raise RuntimeError(f"Empty category: {category}")

        expected = summary["per_category"][category]
        actual_em = float(np.mean([x[0] for x in scores]))
        actual_f1 = float(np.mean([x[1] for x in scores]))

        check_close(
            f"{category} EM", actual_em, expected["em"]
        )
        check_close(
            f"{category} F1", actual_f1, expected["f1"]
        )

    print("\n===== 5. BOOTSTRAP 95% CI =====")

    em_result = bootstrap_ci(
        em_scores,
        n_resamples=args.n_resamples,
        confidence=0.95,
        seed=args.seed
    )

    f1_result = bootstrap_ci(
        f1_scores,
        n_resamples=args.n_resamples,
        confidence=0.95,
        seed=args.seed
    )

    em_low = result_value(
        em_result, ["low", "lower", "ci_low", "lower_bound"]
    )
    em_high = result_value(
        em_result, ["high", "upper", "ci_high", "upper_bound"]
    )

    f1_low = result_value(
        f1_result, ["low", "lower", "ci_low", "lower_bound"]
    )
    f1_high = result_value(
        f1_result, ["high", "upper", "ci_high", "upper_bound"]
    )

    print(
        f"EM: {em_mean*100:.2f}% "
        f"[{em_low*100:.2f}; {em_high*100:.2f}]"
    )
    print(
        f"F1: {f1_mean*100:.2f}% "
        f"[{f1_low*100:.2f}; {f1_high*100:.2f}]"
    )

    print("\n===== 6. SAVE EVIDENCE =====")

    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True
        ).strip()
    except Exception:
        git_commit = None

    result = {
        "experiment": "XLM-R Native Subword",
        "eval_split": summary["eval_split"],
        "n_questions": len(gold_rows),
        "threshold": {
            "value": tuned["null_threshold"],
            "description": "Fixed tuned-on-Dev threshold; not retuned during bootstrap"
        },
        "bootstrap": {
            "method": "percentile",
            "sampling_unit": "question",
            "n_resamples": args.n_resamples,
            "confidence": 0.95,
            "seed": args.seed
        },
        "metrics": {
            "em": {
                "point_estimate": em_mean,
                "ci_low": em_low,
                "ci_high": em_high
            },
            "f1": {
                "point_estimate": f1_mean,
                "ci_low": f1_low,
                "ci_high": f1_high
            }
        },
        "hashes": {
            "gold_normalized_lf_sha256": gold_hash,
            "predictions_raw_sha256": pred_hash,
            "summary_raw_sha256": summary_hash
        },
        "git_commit_before_bootstrap": git_commit,
        "bootstrap_script_sha256": sha256_bytes(Path(__file__).read_bytes()),
        "source_files": {
            "gold": "external working copy: data/processed/viquad/dev.jsonl",
            "gold_path_note": "Absolute machine-specific path omitted; verified by normalized-LF SHA256.",
            "predictions": str(pred_path),
            "summary": str(summary_path)
        }
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8"
    )

    print("Saved:", output_path)
    print("\nBOOTSTRAP COMPLETE: PASS")


if __name__ == "__main__":
    main()