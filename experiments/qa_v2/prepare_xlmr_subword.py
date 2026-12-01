"""XLM-R QA preprocessing using native subword character offsets."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.preprocessing_qa import (
    MAX_LEN,
    MAX_QUESTION_LEN,
    DOC_STRIDE,
    IGNORE_INDEX,
    create_sliding_windows,
    label_sliding_windows,
)
from src.qa_nbest import decode_window


def build_features(row, tokenizer, mode):
    context = row["context"]

    question_ids = tokenizer.encode(
        row["question"], add_special_tokens=False
    )[:MAX_QUESTION_LEN]

    encoded = tokenizer(
        context,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
        verbose=False,
    )

    context_ids = encoded["input_ids"]
    offsets = []

    for index, (a, b) in enumerate(encoded["offset_mapping"]):
        while a < b and context[a].isspace():
            a += 1
        while b > a and context[b - 1].isspace():
            b -= 1
        if 0 <= a < b <= len(context):
            offsets.append((index, a, b))

    assert question_ids and context_ids and offsets

    # Construct windows independently of gold.
    windows = create_sliding_windows(
        question_ids, context_ids
    )

    impossible = row["is_impossible"]

    if impossible:
        features = label_sliding_windows(
            windows, 0, 0, len(question_ids),
            is_impossible=True
        )
        status = "impossible"

    else:
        answer = row["answers"]["text"][0]
        start = row["answers"]["answer_start"][0]
        end = start + len(answer)

        assert context[start:end] == answer

        pairs = [
            (s, e)
            for s, a, _ in offsets if a == start
            for e, _, b in offsets if b == end and e >= s
        ]

        features = windows
        status = "unalignable"

        if pairs:
            s, e = min(pairs, key=lambda p: p[1] - p[0])

            features = label_sliding_windows(
                windows, s, e, len(question_ids)
            )

            status = (
                "aligned"
                if any(f["start_positions"] > 0 for f in features)
                else "not_covered"
            )

        if status != "aligned":
            for f in features:
                f["start_positions"] = IGNORE_INDEX
                f["end_positions"] = IGNORE_INDEX

    for f in features:
        shift = len(question_ids) + 3

        valid = [
            (i, a, b) for i, a, b in offsets
            if f["context_start"] <= i < f["context_end"]
        ]

        # Preserve the existing decoder interface.
        # Each metadata entry represents one subword.
        f["word_spans"] = [[a, b] for i, a, b in valid]

        f["subword_spans"] = [
            [
                shift + i - f["context_start"],
                shift + i - f["context_start"] + 1
            ]
            for i, a, b in valid
        ]

        f.update(
            id=row["id"],
            is_impossible=impossible,
            preprocessing_mode=mode,
            label_status=status,
        )

        assert len(f["input_ids"]) <= MAX_LEN

        for key in ["start_positions", "end_positions"]:
            assert (
                f[key] == IGNORE_INDEX
                or 0 <= f[key] < len(f["input_ids"])
            )

    return features


def self_test(tokenizer):
    row = {
        "id": "smoke-test",
        "question": "Thu do cua Viet Nam la gi?",
        "context": "Ha Noi la thu do cua Viet Nam.",
        "is_impossible": False,
        "answers": {
            "text": ["Ha Noi"],
            "answer_start": [0]
        }
    }

    features = build_features(row, tokenizer, "eval")

    assert any(f["start_positions"] > 0 for f in features)

    f = next(f for f in features if f["start_positions"] > 0)

    starts = [-100.0] * len(f["input_ids"])
    ends = starts.copy()

    starts[f["start_positions"]] = 10.0
    ends[f["end_positions"]] = 10.0

    candidates, _ = decode_window(
        f["input_ids"], starts, ends, tokenizer,
        word_spans=f["word_spans"],
        subword_spans=f["subword_spans"],
        context=row["context"]
    )

    assert candidates[0]["text"] == "Ha Noi"

    changed = dict(row)
    changed["is_impossible"] = True
    changed["answers"] = {
        "text": [], "answer_start": []
    }

    other = build_features(changed, tokenizer, "eval")

    for key in [
        "input_ids", "word_spans", "subword_spans",
        "context_start", "context_end"
    ]:
        assert [x[key] for x in features] == [
            x[key] for x in other
        ]

    print("PASS: XLM-R native subword offsets")
    print("PASS: Decoder reconstructs original span")
    print("PASS: Dev features independent of gold")


def main():
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser()

    p.add_argument("--self-test", action="store_true")
    p.add_argument(
        "--input-dir", type=Path,
        default=ROOT / "data/processed/viquad"
    )
    p.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "data/processed/qa_features_xlmr_subword"
    )
    p.add_argument("--revision", default=None)

    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        "xlm-roberta-base",
        use_fast=True,
        revision=args.revision
    )

    assert tokenizer.is_fast
    assert tokenizer.bos_token_id == 0
    assert tokenizer.sep_token_id == 2
    assert tokenizer.pad_token_id == 1

    self_test(tokenizer)

    if args.self_test:
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for split, expected in [("train", 25686), ("dev", 2768)]:
        stats = Counter()
        ids = set()

        mode = "train" if split == "train" else "eval"

        output = args.output_dir / f"{split}.jsonl"
        temporary = output.with_suffix(".tmp")

        with (args.input_dir / f"{split}.jsonl").open(
            encoding="utf-8-sig"
        ) as src, temporary.open(
            "w", encoding="utf-8", newline="\n"
        ) as dst:

            for line in src:
                if not line.strip():
                    continue

                row = json.loads(line)
                assert row["id"] not in ids

                features = build_features(
                    row, tokenizer, mode
                )

                ids.add(row["id"])

                stats["questions"] += 1
                stats["features"] += len(features)
                stats[features[0]["label_status"]] += 1

                for f in features:
                    dst.write(
                        json.dumps(f, ensure_ascii=False) + "\n"
                    )

        assert len(ids) == expected

        temporary.replace(output)

        report = {
            "model": "xlm-roberta-base",
            "tokenizer": "native_fast_subword_offsets",
            "revision": args.revision,
            "segmentation": "no_external_word_segmentation",
            "split": split,
            "max_length": MAX_LEN,
            "doc_stride": DOC_STRIDE,
            "statistics": dict(stats)
        }

        (args.output_dir / f"{split}_report.json").write_text(
            json.dumps(report, indent=2),
            encoding="utf-8"
        )

        print(json.dumps(report, indent=2))

    print("PASS: Full Train/Dev feature generation")


if __name__ == "__main__":
    main()
