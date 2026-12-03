"""Recompute Samsung query term labels and validate source/answer spans."""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_index import DOMAIN_DIR, normalize_text, sliding_window

BRAND_TOKENS = {"samsung", "galaxy", "s24"}
TECHNICAL_LATIN_TOKENS = {
    "amoled", "camera", "chipset", "dex", "dynamic", "eu", "fhd", "g", "gb",
    "gpu", "gram", "megapixel", "microsd", "mm", "motion", "mp", "nits",
    "sar", "selfie", "slow", "stereo", "tele", "ufs", "usd", "watt", "x",
    "zoom", "128gb", "3.5mm",
}


def extract_samsung_chunks() -> Dict[str, str]:
    try:
        import pdfplumber
    except ImportError as exc:
        raise RuntimeError("Cài pdfplumber để tái tạo chunk Samsung.") from exc

    chunks = {}
    pdf_paths = (
        DOMAIN_DIR / "samsung_galaxy_s24_128gb_device_specs.pdf",
        DOMAIN_DIR / "samsung_galaxy_s24_specifications.pdf",
    )
    for pdf_path in pdf_paths:
        if not pdf_path.exists():
            raise FileNotFoundError(f"Không tìm thấy tài liệu nguồn: {pdf_path}")
        with pdfplumber.open(pdf_path) as pdf:
            for page_index, page in enumerate(pdf.pages):
                text = normalize_text(page.extract_text() or "").strip()
                if not text:
                    continue
                chunk_id = f"s24_{pdf_path.stem}_p{page_index + 1:03d}"
                for child_id, child_text in sliding_window(text, chunk_id):
                    chunks[child_id] = child_text
    return chunks


def _tokens(text: str) -> Set[str]:
    return {token.lower() for token in re.findall(r"\w+(?:\.\w+)*", text)}


def classify_query(question: str, source_texts: List[str]) -> Dict[str, object]:
    """Separate exact gold-token overlap from Latin terms present in the question."""
    question_tokens = _tokens(question)
    source_tokens = set().union(*(_tokens(text) for text in source_texts))
    shared_tokens = sorted(question_tokens & source_tokens)
    non_brand_overlap = set(shared_tokens) - BRAND_TOKENS

    latin_terms = sorted(question_tokens & TECHNICAL_LATIN_TOKENS)
    if non_brand_overlap:
        overlap_level = "technical_loanword"
    elif shared_tokens:
        overlap_level = "brand_only"
    else:
        overlap_level = "none"

    if latin_terms:
        query_group = "technical_loanword"
    elif question_tokens & BRAND_TOKENS:
        query_group = "brand_only"
    else:
        query_group = "none"

    return {
        "token_overlap_level": overlap_level,
        "token_overlap_tokens": shared_tokens,
        "query_latin_term_group": query_group,
        "query_latin_terms": latin_terms,
    }


def validate_source_spans(item: Dict[str, object], chunks: Dict[str, str]) -> List[str]:
    relevant_ids = item.get("relevant_ids") or [item.get("relevant_id")]
    relevant_texts = [chunks[chunk_id] for chunk_id in relevant_ids if chunk_id in chunks]
    errors = []
    evidence = item.get("evidence_text")
    answer = item.get("answer")
    if not isinstance(evidence, str) or not evidence or not any(
        evidence in text for text in relevant_texts
    ):
        errors.append(f"{item.get('id', 'N/A')}: evidence_text is not an exact source span")
    if not isinstance(answer, str) or not answer or not any(
        answer in text for text in relevant_texts
    ):
        errors.append(f"{item.get('id', 'N/A')}: answer is not an exact source span")
    return errors


def classify_items(items: List[Dict[str, object]], chunks: Dict[str, str]) -> Tuple[List[Dict[str, object]], List[str]]:
    errors = []
    for item in items:
        relevant_ids = item.get("relevant_ids") or [item.get("relevant_id")]
        missing_ids = [chunk_id for chunk_id in relevant_ids if chunk_id not in chunks]
        if missing_ids:
            errors.append(f"{item.get('id', 'N/A')}: unknown source chunk(s): {missing_ids}")
            continue
        source_texts = [chunks[chunk_id] for chunk_id in relevant_ids]
        item.update(classify_query(str(item["question"]), source_texts))
        errors.extend(validate_source_spans(item, chunks))
    return items, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Recompute Samsung query labels from source PDFs.")
    parser.add_argument("--write", action="store_true", help="Write recomputed labels to the JSONL file.")
    args = parser.parse_args()

    gold_path = ROOT / "data" / "gold" / "samsung_queries.jsonl"
    items = [json.loads(line) for line in gold_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    items, errors = classify_items(items, extract_samsung_chunks())
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1

    counts = Counter(item["query_latin_term_group"] for item in items)
    print(f"Validated {len(items)} queries; query-term groups: {dict(sorted(counts.items()))}")
    if args.write:
        gold_path.write_text(
            "\n".join(json.dumps(item, ensure_ascii=False) for item in items) + "\n",
            encoding="utf-8",
        )
        print(f"Updated labels in {gold_path}")
    else:
        print("Labels and source spans are valid. Use --write to persist recomputed labels.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
