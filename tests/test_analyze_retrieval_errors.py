"""Unit test cho scripts/analyze_retrieval_errors.py."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import analyze_retrieval_errors as mod


class _FakeRetriever:
    def __init__(self, ids):
        self._ids = ids

    def retrieve(self, query: str, top_k: int = 20):
        return [(did, 1.0 / (i + 1)) for i, did in enumerate(self._ids[:top_k])]


def test_find_top_k_misses_and_seed_sampling():
    ids = [f"viquad_{i:05d}" for i in range(10)]
    bm25 = _FakeRetriever(ids)
    dense = _FakeRetriever(ids)
    titles = {did: f"Title {did}" for did in ids}
    texts = {did: f"Text {did}" for did in ids}

    queries = [
        {"query_index": 0, "question": "q0", "relevant_id": "viquad_00001", "gold_title": "T0"},
        {"query_index": 1, "question": "q1", "relevant_id": "viquad_00007", "gold_title": "T1"},
        {"query_index": 2, "question": "q2", "relevant_id": "viquad_00008", "gold_title": "T2"},
        {"query_index": 3, "question": "q3", "relevant_id": "viquad_00009", "gold_title": "T3"},
    ]

    misses = mod.find_top_k_misses(queries, bm25, dense, titles, texts, top_k=5, rrf_k=15, do_rerank=False)
    assert [m["query_index"] for m in misses] == [1, 2, 3]
    assert misses[0]["top1_id"] == "viquad_00000"

    s1 = mod.sample_misses(misses, sample_size=2, seed=42)
    s2 = mod.sample_misses(misses, sample_size=2, seed=42)
    assert [x["query_index"] for x in s1] == [x["query_index"] for x in s2]
    assert len(s1) == 2
