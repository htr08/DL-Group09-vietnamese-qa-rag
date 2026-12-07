"""Unit tests for scripts/plot_retrieval_recall.py."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.plot_retrieval_recall import (
    FALLBACK_SERIES,
    _extract_panel_from_json,
    _normalize_fallback,
    render_recall_svg,
)


def test_render_recall_svg_from_fallback():
    vq = _normalize_fallback(FALLBACK_SERIES["viquad_test"])
    dm = _normalize_fallback(FALLBACK_SERIES["domain_test"])
    svg = render_recall_svg(vq, dm)
    assert svg.startswith("<svg ")
    assert "ViQuAD Public Test" in svg
    assert "Miền Quy chế Test" in svg
    assert "Hybrid RRF" in svg
    assert "94.8%" in svg
    assert "100.0%" in svg


def test_extract_panel_from_json(tmp_path):
    sample = {
        "n_chunks": 216,
        "results": [
            {
                "method": "BM25",
                "n_queries": 63,
                "R@1": 0.7143,
                "R@3": 0.8889,
                "R@5": 0.9365,
                "R@10": 0.9524,
                "R@20": 1.0,
            },
            {
                "method": "Hybrid RRF (k=60)",
                "n_queries": 63,
                "R@1": 0.8254,
                "R@3": 0.9683,
                "R@5": 0.9683,
                "R@10": 1.0,
                "R@20": 1.0,
            },
        ],
    }
    p = tmp_path / "domain.json"
    p.write_text(json.dumps(sample), encoding="utf-8")
    panel = _extract_panel_from_json(p, "Miền Quy chế Test")
    assert panel["title"] == "Miền Quy chế Test (N=63, 216 đoạn)"
    assert panel["methods"]["BM25"] == [0.7143, 0.8889, 0.9365, 0.9524, 1.0]
    assert panel["methods"]["Hybrid RRF"][3] == 1.0
