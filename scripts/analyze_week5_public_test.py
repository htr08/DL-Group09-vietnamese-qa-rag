#!/usr/bin/env python3
"""Reproducible Week-5 T4 paired Public-Test error analysis.

This script does NOT run model inference, train models, alter checkpoints, or tune thresholds.
It reads the frozen per-question predictions and gold answers already saved in
A_WEEK5_FINAL_TEST_EVIDENCE, verifies their hashes, recomputes EM/F1 with the
project's src/qa_metrics.py, pairs PhoBERT and XLM-R by question ID, and draws a
seeded stratified manual-review sample.

Usage:
  python analyze_week5_public_test.py \
      --evidence /path/to/A_WEEK5_FINAL_TEST_EVIDENCE.zip \
      --source /path/to/A_WEEK5_SOURCE.zip \
      --out /path/to/A_WEEK5_T4_ERROR_ANALYSIS

`--evidence` and `--source` may also be paths to Kaggle-auto-extracted folders.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import tempfile
import subprocess
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

EXPECTED_EVIDENCE_SHA = "dbf2eba7a3f46899ed1b10db8263c80044a0cbe962129fcf5af0da9e561edb47"
EXPECTED_SOURCE_TREE_SHA256_LF = "e09900c17498207fd38710b31d75682f3f91db33de63c61be934adbd5d85bcd0"

SOURCE_FILES = [
    "data/splits/gold_split.json", "data/splits/viquad_dev_titles.txt", "data/splits/viquad_split_meta.json",
    "docs/results/qa_v2/README.md", "docs/results/qa_v2/annotation_provenance.md", "docs/results/qa_v2/audit_summary.json",
    "docs/results/qa_v2/b1_summary.json", "docs/results/qa_v2/gold_checks.md",
    "docs/results/qa_v2/metrics/A_v2_phobert_lr2e-5_seed12_nbest20/evaluation_record.json",
    "docs/results/qa_v2/metrics/A_v2_phobert_lr2e-5_seed12_nbest20/summary.json",
    "docs/results/qa_v2/metrics/A_v2_phobert_lr3e-5_seed12_nbest20/evaluation_record.json",
    "docs/results/qa_v2/metrics/A_v2_phobert_lr3e-5_seed12_nbest20/summary.json",
    "docs/results/qa_v2/metrics/A_v2_phobert_lr5e-5_seed123_nbest20/evaluation_record.json",
    "docs/results/qa_v2/metrics/A_v2_phobert_lr5e-5_seed123_nbest20/summary.json",
    "docs/results/qa_v2/metrics/A_v2_phobert_lr5e-5_seed12_nbest1/evaluation_record.json",
    "docs/results/qa_v2/metrics/A_v2_phobert_lr5e-5_seed12_nbest1/summary.json",
    "docs/results/qa_v2/metrics/A_v2_phobert_lr5e-5_seed12_nbest10/evaluation_record.json",
    "docs/results/qa_v2/metrics/A_v2_phobert_lr5e-5_seed12_nbest10/summary.json",
    "docs/results/qa_v2/metrics/A_v2_phobert_lr5e-5_seed12_nbest20/evaluation_record.json",
    "docs/results/qa_v2/metrics/A_v2_phobert_lr5e-5_seed12_nbest20/summary.json",
    "docs/results/qa_v2/metrics/A_v2_phobert_lr5e-5_seed12_nbest5/evaluation_record.json",
    "docs/results/qa_v2/metrics/A_v2_phobert_lr5e-5_seed12_nbest5/summary.json",
    "docs/results/qa_v2/metrics/A_v2_phobert_lr5e-5_seed42_nbest20/evaluation_record.json",
    "docs/results/qa_v2/metrics/A_v2_phobert_lr5e-5_seed42_nbest20/summary.json",
    "docs/results/qa_v2/metrics/A_v2_phobert_noseg_lr5e-5_seed12_nbest20/evaluation_record.json",
    "docs/results/qa_v2/metrics/A_v2_phobert_noseg_lr5e-5_seed12_nbest20/summary.json",
    "docs/results/qa_v2/metrics/A_v2_xlmr_lr5e-5_seed12_nbest20/evaluation_record.json",
    "docs/results/qa_v2/metrics/A_v2_xlmr_lr5e-5_seed12_nbest20/summary.json",
    "docs/results/qa_v2/metrics/README.md", "docs/results/qa_v2/metrics/decoder_ablation.json",
    "docs/results/qa_v2/metrics/phobert_seed_results.json", "docs/results/qa_v2/official_bootstrap_ci.json",
    "docs/results/qa_v2/phobert_lr_grid.json", "docs/results/qa_v2/phobert_three_seed_summary.json",
    "docs/results/qa_v2/provenance/66_dev_errors_to_review.csv",
    "docs/results/qa_v2/provenance/dev_predictions.jsonl", "docs/results/qa_v2/wandb_runs.md",
    "docs/results/qa_v2/xlmr_subword/SHA256SUMS.json",
    "docs/results/qa_v2/xlmr_subword/evaluation/bootstrap_ci.json",
    "docs/results/qa_v2/xlmr_subword/evaluation/dev_predictions.jsonl",
    "docs/results/qa_v2/xlmr_subword/evaluation/nbest_dev.jsonl",
    "docs/results/qa_v2/xlmr_subword/evaluation/summary.json",
    "docs/results/qa_v2/xlmr_subword/original_zip_sha256.txt",
    "docs/results/qa_v2/xlmr_subword/preprocessing/features/dev_report.json",
    "docs/results/qa_v2/xlmr_subword/preprocessing/features/train_report.json",
    "docs/results/qa_v2/xlmr_subword/preprocessing/input_hashes.json",
    "docs/results/qa_v2/xlmr_subword/run_linkage.json",
    "docs/results/qa_v2/xlmr_subword/training/history.json",
    "experiments/qa_v2/bootstrap_xlmr_ci.py", "experiments/qa_v2/log_xlmr_subword_eval.py",
    "experiments/qa_v2/original_v2.ipynb", "experiments/qa_v2/prepare_baseline_v2.py",
    "experiments/qa_v2/prepare_xlmr_subword.py", "experiments/qa_v2/source_provenance.json",
    "experiments/qa_v2/xlmr_subword_rerun.ipynb", "requirements.txt",
    "scripts/analyze_clean_dev_errors.py", "scripts/build_index.py", "scripts/diagnose_preprocessing_errors.py",
    "scripts/download_data.py", "scripts/eval_qa_nbest.py", "scripts/fix_answer_start.py",
    "scripts/gold_tool.py", "scripts/prepare_viquad_qa.py", "scripts/preprocess_qa.py",
    "scripts/run_b1_domain_dev.py", "scripts/run_eval.py", "src/__init__.py", "src/generate.py",
    "src/gold.py", "src/metrics.py", "src/pipeline.py", "src/preprocessing_qa.py",
    "src/qa_metrics.py", "src/qa_nbest.py", "src/qa_resume.py", "src/retrieval.py",
    "src/tracking.py", "src/train_qa.py",
]

EXPECTED_SAMPLE_QUOTAS = {
    "both_wrong": 120,
    "phobert_only_wrong": 40,
    "xlmr_only_wrong": 80,
    "both_correct_control": 30,
}
TAXONOMY = [
    "false_refusal_descriptive",
    "false_refusal_factoid",
    "gold_answerability_dispute",
    "gold_context_ambiguity",
    "question_premise_mismatch",
    "question_type_mismatch",
    "span_extra_clause",
    "span_extra_modifier",
    "span_too_short",
    "wrong_actor_or_entity",
    "wrong_entity_or_relation",
    "wrong_event_or_scope",
    "wrong_event_or_semantics",
    "wrong_time_reference",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tree(root: Path) -> str:
    """Hash the pinned source tree after canonical LF normalization."""
    h = hashlib.sha256()
    for rel in SOURCE_FILES:
        p = root / rel
        if not p.is_file():
            raise AssertionError(f"Missing pinned source file: {rel}")
        content = p.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        h.update(rel.encode("utf-8"))
        h.update(bytes([0]))
        h.update(hashlib.sha256(content).digest())
        h.update(bytes([10]))
    return h.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise AssertionError(f"Invalid JSONL {path}:{line_no}: {e}") from e
    return rows


def find_evidence_root(path: Path, work: Path) -> tuple[Path, str]:
    if path.is_file() and path.suffix.lower() == ".zip":
        if sha256_file(path) != EXPECTED_EVIDENCE_SHA:
            raise AssertionError("Evidence ZIP SHA256 does not match the uploaded frozen evidence archive")
        dest = work / "evidence_extracted"
        dest.mkdir(parents=True, exist_ok=False)
        with zipfile.ZipFile(path) as zf:
            for member in zf.infolist():
                target = (dest / member.filename).resolve()
                if not target.is_relative_to(dest.resolve()):
                    raise AssertionError(f"Unsafe ZIP path: {member.filename}")
            zf.extractall(dest)
        return dest, "zip_sha256_verified_and_extracted"
    if path.is_dir():
        candidates = [p.parent for p in path.rglob("run_manifest.json")
                      if (p.parent / "results/phobert_per_question.jsonl").is_file()
                      and (p.parent / "results/xlmr_per_question.jsonl").is_file()]
        # The supplied folder itself may already be the evidence root.
        if ((path / "run_manifest.json").is_file()
                and (path / "results/phobert_per_question.jsonl").is_file()
                and (path / "results/xlmr_per_question.jsonl").is_file()):
            candidates.append(path)
        candidates = sorted(set(p.resolve() for p in candidates))
        if len(candidates) != 1:
            raise AssertionError(f"Could not uniquely locate extracted evidence root under {path}: {candidates}")
        return candidates[0], "kaggle_auto_extracted_internal_hashes_verified"
    raise FileNotFoundError(path)


def find_source_root(path: Path, work: Path, expected_sha: str, expected_tree: str) -> tuple[Path, str]:
    if path.is_file() and path.suffix.lower() == ".zip":
        actual = sha256_file(path)
        if actual != expected_sha:
            raise AssertionError(f"Source ZIP SHA mismatch: {actual} != {expected_sha}")
        dest = work / "source_extracted"
        dest.mkdir(parents=True, exist_ok=False)
        with zipfile.ZipFile(path) as zf:
            for member in zf.infolist():
                target = (dest / member.filename).resolve()
                if not target.is_relative_to(dest.resolve()):
                    raise AssertionError(f"Unsafe source ZIP path: {member.filename}")
            zf.extractall(dest)
        roots = [p.parent.parent for p in dest.rglob("src/qa_metrics.py")
                 if (p.parent.parent / "scripts/eval_qa_nbest.py").is_file()]
        if len(set(roots)) != 1:
            raise AssertionError(f"Could not uniquely locate source root in {dest}: {roots}")
        root = roots[0]
        tree = sha256_tree(root)
        if tree != expected_tree:
            raise AssertionError(f"Extracted source tree SHA mismatch: {tree} != {expected_tree}")
        return root, "zip_and_source_tree_verified"
    if path.is_dir():
        candidates = [p.parent.parent for p in path.rglob("src/qa_metrics.py")
                      if (p.parent.parent / "scripts/eval_qa_nbest.py").is_file()]
        if (path / "src/qa_metrics.py").is_file() and (path / "scripts/eval_qa_nbest.py").is_file():
            candidates.append(path)
        candidates = sorted(set(p.resolve() for p in candidates))
        if len(candidates) != 1:
            raise AssertionError(f"Could not uniquely locate extracted source root under {path}: {candidates}")
        root = candidates[0]
        tree = sha256_tree(root)
        if tree != expected_tree:
            raise AssertionError(f"Extracted source tree SHA mismatch: {tree} != {expected_tree}")
        return root, "kaggle_auto_extracted_source_tree_verified"
    raise FileNotFoundError(path)


def load_project_metrics(source_root: Path):
    metrics_path = source_root / "src/qa_metrics.py"
    spec = importlib.util.spec_from_file_location("week5_project_qa_metrics", metrics_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load project metric implementation: {metrics_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def allocate_largest_remainder(populations: dict[str, int], quota: int) -> dict[str, int]:
    total = sum(populations.values())
    if quota > total:
        raise ValueError(f"Quota {quota} exceeds population {total}")
    raw = {k: quota * v / total for k, v in populations.items()}
    alloc = {k: int(math.floor(v)) for k, v in raw.items()}
    remainder = quota - sum(alloc.values())
    order = sorted(populations, key=lambda k: (-(raw[k] - alloc[k]), k))
    for k in order[:remainder]:
        alloc[k] += 1
    return alloc


def extract_taxonomy(source_root: Path) -> list[str]:
    readme = (source_root / "docs/results/qa_v2/README.md").read_text(encoding="utf-8")
    present = [label for label in TAXONOMY if re.search(rf"`{re.escape(label)}`", readme)]
    if set(present) != set(TAXONOMY):
        raise AssertionError("The 14 expected V2 taxonomy labels were not all found in the frozen source README")
    return present


def make_pair_table(evidence_root: Path, metric_module) -> tuple[pd.DataFrame, dict[str, Any]]:
    per_model: dict[str, dict[str, dict[str, Any]]] = {}
    verification: dict[str, Any] = {}
    for model in ("phobert", "xlmr"):
        path = evidence_root / f"results/{model}_per_question.jsonl"
        records = read_jsonl(path)
        ids = [str(r["id"]) for r in records]
        if len(ids) != len(set(ids)):
            raise AssertionError(f"Duplicate question IDs in {model} per-question file")
        if len(records) != 3814:
            raise AssertionError(f"Expected 3814 {model} records, got {len(records)}")
        mapping = {str(r["id"]): r for r in records}

        raw_pred_path = evidence_root / f"evaluation/{model}/public_test_predictions.jsonl"
        raw_predictions = {str(r["id"]): r["prediction"] for r in read_jsonl(raw_pred_path)}
        if set(raw_predictions) != set(mapping):
            raise AssertionError(f"{model}: raw predictions IDs differ from per-question IDs")

        em_values, f1_values, auto_types = [], [], []
        for qid, row in mapping.items():
            pred = row["prediction"]
            refs = row["gold_answers"]
            if not isinstance(refs, list) or not refs:
                raise AssertionError(f"{model} {qid}: gold_answers must be a non-empty list")
            if pred != raw_predictions[qid]:
                raise AssertionError(f"{model} {qid}: per-question prediction differs from official raw prediction")
            em = float(metric_module.exact_match_score(pred, refs))
            f1 = float(metric_module.f1_score(pred, refs))
            if not math.isclose(em, float(row["em"]), rel_tol=0, abs_tol=1e-12):
                raise AssertionError(f"{model} {qid}: stored EM differs from recomputed project EM")
            if not math.isclose(f1, float(row["f1"]), rel_tol=0, abs_tol=1e-12):
                raise AssertionError(f"{model} {qid}: stored F1 differs from recomputed project F1")
            gold_has_answer = any(metric_module.normalize_answer(a) for a in refs)
            if row["category"] == "HasAns" and not gold_has_answer:
                raise AssertionError(f"{model} {qid}: HasAns category conflicts with gold_answers")
            if row["category"] == "NoAns" and gold_has_answer:
                raise AssertionError(f"{model} {qid}: NoAns category conflicts with gold_answers")
            if em == 1.0:
                err = "exact_match"
            elif not gold_has_answer and metric_module.normalize_answer(pred):
                err = "false_answer"
            elif gold_has_answer and not metric_module.normalize_answer(pred):
                err = "false_refusal"
            else:
                err = "span_mismatch"
            if row.get("automatic_error_type") != err:
                raise AssertionError(f"{model} {qid}: stored automatic_error_type={row.get('automatic_error_type')} != recomputed {err}")
            em_values.append(em)
            f1_values.append(f1)
            auto_types.append(err)

        summary = read_json(evidence_root / f"results/{model}_summary.json")
        if summary["questions"] != 3814:
            raise AssertionError(f"{model}: summary question count mismatch")
        if not math.isclose(float(np.mean(em_values)), float(summary["em"]), abs_tol=1e-12, rel_tol=0):
            raise AssertionError(f"{model}: recomputed aggregate EM differs from summary")
        if not math.isclose(float(np.mean(f1_values)), float(summary["f1"]), abs_tol=1e-12, rel_tol=0):
            raise AssertionError(f"{model}: recomputed aggregate F1 differs from summary")
        per_model[model] = mapping
        verification[model] = {
            "questions": len(mapping),
            "unique_ids": len(set(ids)),
            "raw_prediction_rows": len(raw_predictions),
            "raw_predictions_match_per_question": True,
            "em_recomputed_matches_per_question_and_summary": True,
            "f1_recomputed_matches_per_question_and_summary": True,
            "automatic_error_type_recomputed_matches": True,
            "em_pct_recomputed": float(np.mean(em_values) * 100),
            "f1_pct_recomputed": float(np.mean(f1_values) * 100),
            "automatic_error_counts": dict(Counter(auto_types)),
        }

    p, x = per_model["phobert"], per_model["xlmr"]
    if set(p) != set(x):
        raise AssertionError("PhoBERT and XLM-R ID sets differ")
    rows = []
    for qid in sorted(p):
        a, b = p[qid], x[qid]
        for field in ("category", "question", "context", "gold_answers"):
            if a[field] != b[field]:
                raise AssertionError(f"Question-level source mismatch between models: {qid} field={field}")
        pe, xe = float(a["em"]), float(b["em"])
        if pe == 1.0 and xe == 1.0:
            pair_group = "both_correct_control"
        elif pe == 0.0 and xe == 0.0:
            pair_group = "both_wrong"
        elif pe == 0.0 and xe == 1.0:
            pair_group = "phobert_only_wrong"
        elif pe == 1.0 and xe == 0.0:
            pair_group = "xlmr_only_wrong"
        else:
            raise AssertionError(f"Unexpected non-binary EM values for {qid}: {pe}, {xe}")
        rows.append({
            "id": qid,
            "split": "public_test",
            "category": a["category"],
            "question": a["question"],
            "context": a["context"],
            "gold_answers": json.dumps(a["gold_answers"], ensure_ascii=False),
            "phobert_prediction": a["prediction"],
            "phobert_em": pe,
            "phobert_f1": float(a["f1"]),
            "phobert_automatic_error_type": a["automatic_error_type"],
            "xlmr_prediction": b["prediction"],
            "xlmr_em": xe,
            "xlmr_f1": float(b["f1"]),
            "xlmr_automatic_error_type": b["automatic_error_type"],
            "pair_group": pair_group,
        })
    df = pd.DataFrame(rows)
    if len(df) != 3814 or df["id"].nunique() != 3814:
        raise AssertionError("Paired table does not contain exactly 3814 unique questions")
    verification["pairing"] = {
        "paired_questions": len(df),
        "unique_ids": int(df["id"].nunique()),
        "all_ids_match": True,
        "question_context_gold_category_match": True,
    }
    return df, verification


def build_review_sample(df: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, dict[str, Any]]:
    work = df.copy()
    work["sampling_stratum"] = work["pair_group"]
    work["sampling_substratum"] = ""
    m = work["pair_group"] == "both_wrong"
    work.loc[m, "sampling_substratum"] = (
        work.loc[m, "phobert_automatic_error_type"] + "__" +
        work.loc[m, "xlmr_automatic_error_type"]
    )
    m = work["pair_group"] == "phobert_only_wrong"
    work.loc[m, "sampling_substratum"] = work.loc[m, "phobert_automatic_error_type"]
    m = work["pair_group"] == "xlmr_only_wrong"
    work.loc[m, "sampling_substratum"] = work.loc[m, "xlmr_automatic_error_type"]
    m = work["pair_group"] == "both_correct_control"
    work.loc[m, "sampling_substratum"] = work.loc[m, "category"]

    rng = np.random.default_rng(seed)
    selected_frames = []
    strata_log = {}
    for group, quota in EXPECTED_SAMPLE_QUOTAS.items():
        group_df = work[work["pair_group"] == group]
        populations = group_df["sampling_substratum"].value_counts().sort_index().to_dict()
        allocations = allocate_largest_remainder(populations, quota)
        for sub, n_take in sorted(allocations.items()):
            if n_take <= 0:
                continue
            candidates = group_df[group_df["sampling_substratum"] == sub].sort_values("id")
            chosen_idx = rng.choice(candidates.index.to_numpy(), size=n_take, replace=False)
            chosen = work.loc[chosen_idx].copy()
            pop_n = int(len(candidates))
            chosen["population_in_substratum"] = pop_n
            chosen["sample_in_substratum"] = int(n_take)
            chosen["design_weight"] = pop_n / n_take
            selected_frames.append(chosen)
            strata_log[f"{group}::{sub}"] = {
                "population": pop_n,
                "sample": int(n_take),
                "design_weight": pop_n / n_take,
            }

    sample = pd.concat(selected_frames, ignore_index=True)
    group_order = {k: i for i, k in enumerate(EXPECTED_SAMPLE_QUOTAS)}
    sample["_group_order"] = sample["pair_group"].map(group_order)
    sample = sample.sort_values(["_group_order", "sampling_substratum", "id"]).drop(columns="_group_order")
    sample.insert(0, "review_order", np.arange(1, len(sample) + 1))
    sample["sample_selected"] = True

    expected_n = sum(EXPECTED_SAMPLE_QUOTAS.values())
    if len(sample) != expected_n or sample["id"].nunique() != expected_n:
        raise AssertionError("Review sample size/unique-ID validation failed")
    actual = sample["pair_group"].value_counts().to_dict()
    if actual != EXPECTED_SAMPLE_QUOTAS:
        raise AssertionError(f"Review sample quotas mismatch: {actual}")

    return sample, {
        "seed": seed,
        "sample_size": len(sample),
        "quotas": EXPECTED_SAMPLE_QUOTAS,
        "actual_pair_group_counts": actual,
        "sampling_algorithm": "numpy.default_rng(seed), proportional largest-remainder allocation within pair_group and ordered automatic-error sub-strata; IDs sorted before seeded sampling",
        "strata": strata_log,
    }

def write_excel(sample: pd.DataFrame, out_path: Path) -> None:
    sample.to_excel(out_path, index=False, sheet_name="Review_270")
    wb = load_workbook(out_path)
    ws = wb["Review_270"]
    ws.freeze_panes = "F2"
    ws.auto_filter.ref = ws.dimensions
    ws.row_dimensions[1].height = 36
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(wrap_text=True, vertical="center")

    header_map = {cell.value: cell.column for cell in ws[1]}
    widths = {
        "review_order": 10, "id": 18, "split": 14, "category": 12,
        "question": 48, "context": 80, "gold_answers": 42,
        "phobert_prediction": 48, "xlmr_prediction": 48,
        "pair_group": 23, "sampling_substratum": 38,
        "design_weight": 14,
    }
    for name, width in widths.items():
        if name in header_map:
            ws.column_dimensions[get_column_letter(header_map[name])].width = width

    wrap_columns = {
        header_map.get("question"), header_map.get("context"),
        header_map.get("gold_answers"), header_map.get("phobert_prediction"),
        header_map.get("xlmr_prediction"),
    }
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=cell.column in wrap_columns)
    wb.save(out_path)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", required=True, help="Frozen evidence ZIP or extracted evidence folder")
    ap.add_argument("--source", required=True, help="Frozen source ZIP or extracted source folder")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--include-private-review", action="store_true", help="Export full review worklist outside Git; keep it restricted")
    args = ap.parse_args()
    # Use a unique temporary extraction directory; never delete a fixed user folder.
    work = Path(tempfile.mkdtemp(prefix="week5_t4_work_"))
    out = Path(args.out).resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out}")
    # Refuse output paths inside the Git worktree.
    probe = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    repo_root = Path(probe.stdout.strip()).resolve() if probe.returncode == 0 else None
    if repo_root is not None:
        try:
            out.relative_to(repo_root)
        except ValueError:
            pass
        else:
            raise ValueError("Output directory must be outside the Git worktree.")

    out.mkdir(parents=True, exist_ok=False)
    evidence_root, evidence_mode = find_evidence_root(Path(args.evidence).resolve(), work)
    manifest = read_json(evidence_root / "run_manifest.json")
    source_root, source_mode = find_source_root(
        Path(args.source).resolve(), work,
        manifest["source_archive_sha256_expected"], EXPECTED_SOURCE_TREE_SHA256_LF
    )
    # Validate that the frozen V2 source snapshot contains the complete 14-label Dev taxonomy.
    dev_taxonomy = extract_taxonomy(source_root)
    if len(dev_taxonomy) != 14:
        raise AssertionError("Unexpected Dev taxonomy size")

    # Verify every payload file listed in the evidence archive's internal SHA256 manifest.
    sha_manifest = read_json(evidence_root / "SHA256SUMS.json")
    verified = []
    for rel, expected in sha_manifest.items():
        p = evidence_root / rel
        if not p.is_file():
            raise AssertionError(f"Evidence file missing: {rel}")
        actual = sha256_file(p)
        if actual != expected:
            raise AssertionError(f"Evidence SHA mismatch for {rel}: {actual} != {expected}")
        verified.append(rel)
    if len(verified) != 29:
        raise AssertionError(f"Expected 29 evidence payload files, verified {len(verified)}")

    # Confirm source metric code and the 14-label taxonomy from the frozen source snapshot.
    metric_module = load_project_metrics(source_root)
    df, model_verification = make_pair_table(evidence_root, metric_module)

    # Check official run manifest invariants; never change thresholds or run inference here.
    if manifest["dataset"]["questions"] != 3814:
        raise AssertionError("Unexpected dataset question count in official run manifest")
    for model in ("phobert", "xlmr"):
        if manifest["features"][model]["mode"] != "predict":
            raise AssertionError(f"Unexpected feature mode for {model}")
        if manifest["features"][model]["questions"] != 3814:
            raise AssertionError(f"Unexpected question count for {model}")
    if manifest.get("training") is not False or manifest.get("test_threshold_tuning") is not False:
        raise AssertionError("Official manifest does not confirm inference-only/no Test tuning")

    sample, sample_meta = build_review_sample(df, args.seed)
    # Export only IDs, predictions, metrics and sample metadata by default.
    private_cols = ["question", "context", "gold_answers"]
    df.drop(columns=private_cols).to_csv(out / "paired_test_3814_minimal.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    sample.drop(columns=private_cols).to_csv(out / "paired_test_review_270_minimal.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    if args.include_private_review:
        sample.to_csv(out / "private_review_270.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
        write_excel(sample, out / "private_review_270.xlsx")

    pair_counts = df["pair_group"].value_counts().to_dict()
    automatic_counts = {
        model: model_verification[model]["automatic_error_counts"]
        for model in ("phobert", "xlmr")
    }
    summaries = {model: read_json(evidence_root / f"results/{model}_summary.json") for model in ("phobert", "xlmr")}
    paired_bootstrap = read_json(evidence_root / "results/paired_bootstrap_phobert_minus_xlmr.json")
    summary = {
        "task": "Week 5 T4 paired Public-Test error analysis",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "evidence_zip_sha256_expected": EXPECTED_EVIDENCE_SHA,
        "evidence_delivery_mode": evidence_mode,
        "evidence_internal_files_verified": len(verified),
        "evidence_internal_sha256_manifest_verified": True,
        "source_archive_sha256": manifest["source_archive_sha256_expected"],
        "source_tree_sha256_recorded_raw": manifest["source_tree_sha256"],
        "source_tree_sha256_lf": sha256_tree(source_root),
        "source_delivery_mode": source_mode,
        "source_commit": manifest["source_commit"],
        "project_metric_file_sha256": sha256_file(source_root / "src/qa_metrics.py"),
        "analysis_script_sha256": sha256_file(Path(__file__).resolve()),
        "official_eval_script_sha256": manifest["eval_script_sha256"],
        "dataset": manifest["dataset"],
        "official_thresholds_unchanged": {m: manifest["models"][m]["threshold"] for m in ("phobert", "xlmr")},
        "no_training_or_test_threshold_tuning": True,
        "official_inference_repeated": False,
        "verification": model_verification,
        "pairwise_em_groups": pair_counts,
        "automatic_error_type_counts": automatic_counts,
        "official_public_test_metrics": {
            m: {"em_pct": summaries[m]["em"] * 100, "f1_pct": summaries[m]["f1"] * 100,
                "threshold_from_dev": summaries[m]["threshold_from_dev"]}
            for m in ("phobert", "xlmr")
        },
        "official_paired_bootstrap_phobert_minus_xlmr": paired_bootstrap,
        "review_sample": sample_meta,
        "interpretation_limit": (
            "Automatic error types are coarse rule-based diagnostics from answerability and EM; "
            "they do not identify semantic causes and must be interpreted alongside the "
            "detailed review of each question."
        ),
    }
    (out / "week5_t4_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Week 5 – T4: Reproducible paired Public-Test error analysis", "",
        "## Reproducibility and provenance", "",
        f"- Evidence ZIP SHA256: `{EXPECTED_EVIDENCE_SHA}`.",
        f"- Evidence internal payload files verified: **{len(verified)}/29**.",
        f"- Source commit: `{manifest['source_commit']}`.",
        f"- Source tree SHA256: `{manifest['source_tree_sha256']}`.",
        f"- Project metric implementation: `src/qa_metrics.py` (SHA256 `{summary['project_metric_file_sha256']}`).",
        f"- Dataset: `{manifest['dataset']['dataset']}` revision `{manifest['dataset']['revision']}`, split `{manifest['dataset']['hf_split']}`, n=3,814.",
        "- Predictions were read from the frozen evidence; raw official prediction files were cross-checked against per-question records.",
        "- EM/F1 were recomputed with the project's own metric implementation and matched the stored per-question and aggregate metrics.",
        "- No training, checkpoint changes, Test threshold tuning, or repeat inference was performed.", "",
        "## Official Public-Test metrics", "",
        "| Model | Threshold from Dev | EM | F1 |", "|---|---:|---:|---:|",
    ]
    for m in ("phobert", "xlmr"):
        s = summaries[m]
        lines.append(f"| {m} | {s['threshold_from_dev']:.10f} | {s['em']*100:.2f}% | {s['f1']*100:.2f}% |")
    lines += ["", "## Paired exact-match outcomes", "", "| Group | Questions |", "|---|---:|"]
    for k in EXPECTED_SAMPLE_QUOTAS:
        lines.append(f"| {k} | {pair_counts.get(k, 0)} |")
    lines += ["", "## Coarse automatic error types", "", "| Model | Type | Count |", "|---|---|---:|"]
    for m in ("phobert", "xlmr"):
        for typ, n in sorted(automatic_counts[m].items()):
            if typ != "exact_match":
                lines.append(f"| {m} | `{typ}` | {n} |")
    lines += [
        "", "**Important:** `span_mismatch`, `false_answer`, and `false_refusal` are deterministic, coarse categories derived from EM, Gold answerability, and prediction emptiness. They do not identify semantic causes and must not be presented as manually adjudicated taxonomy labels.",
        "", "## Manual-review sample", "",
        f"- Total: **{sample_meta['sample_size']} questions**, seed `{args.seed}`.",
        "- Quotas: 120 both wrong; 40 PhoBERT-only wrong; 80 XLM-R-only wrong; 30 both-correct controls.",
        "- Within each pairwise group, sample allocation across automatic-error sub-strata uses proportional largest-remainder allocation. Rows are selected without replacement by a single NumPy Generator after sorting IDs; the seed and stratum population/sample counts are saved.",
        "- `design_weight = population_in_substratum / sample_in_substratum`. The sample is disproportionate across pairwise groups by design; do not report unweighted sample proportions as population error rates.",
        "- Đây là mẫu được chọn để rà soát; nhãn kết luận cuối được lưu riêng trong bảng kết quả của A.",
        "", "## How to reproduce", "",
        "```bash",
        "python analyze_week5_public_test.py --evidence A_WEEK5_FINAL_TEST_EVIDENCE.zip --source A_WEEK5_SOURCE.zip --out A_WEEK5_T4_ERROR_ANALYSIS --seed 42",
        "```",
        "", "## Files", "",
        "- `paired_test_3814_minimal.csv`: IDs, paired predictions and recomputed metrics; no source question/context/Gold text.",
        "- `paired_test_review_270_minimal.csv`: seeded sample, IDs and design metadata only (plus predictions and scores).",
        "- Optional `private_review_270.csv` and `.xlsx` are generated only with `--include-private-review`; keep outside Git. The XLSX has filters and frozen panes, not dropdown validation.",
        "- `week5_t4_summary.json`: machine-readable provenance, checks, metrics, and sampling details.",
        "- `t4_automatic_error_summary.md`: this report.",
        "- `analyze_week5_public_test.py`: reproducible analysis code.",
    ]
    (out / "t4_automatic_error_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    shutil.copy2(Path(__file__).resolve(), out / "analyze_week5_public_test.py")

    # Save the run log, then hash every deliverable except the checksum manifest itself.
    log = [
        "PASS: evidence internal SHA256 manifest 29/29",
        f"PASS: source tree {manifest['source_tree_sha256']}",
        "PASS: 3814 unique PhoBERT IDs; 3814 unique XLM-R IDs",
        "PASS: raw official predictions match per-question predictions for both models",
        "PASS: question/context/category/gold match between models for all IDs",
        "PASS: EM/F1 recomputed with frozen project metric code and match per-question + aggregate summaries",
        "PASS: automatic error types independently recomputed and match evidence",
        f"PASS: pairwise group counts {pair_counts}",
        f"PASS: manual-review sample n={len(sample)} seed={args.seed} quotas={sample_meta['actual_pair_group_counts']}",
        "PASS: no model inference, training, threshold tuning, or manual taxonomy labels",
    ]
    (out / "run_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    output_hashes = {p.name: sha256_file(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != "output_sha256sums.json"}
    (out / "output_sha256sums.json").write_text(json.dumps(output_hashes, indent=2) + "\n", encoding="utf-8")
    print("\n".join(log))
    print("OUTPUT:", out)


if __name__ == "__main__":
    main()
