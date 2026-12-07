"""Unit tests for scripts/plot_retrieval_recall.py."""
from pathlib import Path
import json
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.plot_retrieval_recall import (
    _extract_panel_from_json,
    load_panels,
    render_recall_svg,
)


def _sample_json(n_queries: int, n_chunks: int, r1: float, r10: float) -> str:
    return json.dumps(
        {
            "n_chunks": n_chunks,
            "results": [
                {
                    "method": "BM25",
                    "n_queries": n_queries,
                    "R@1": 0.65,
                    "R@3": 0.80,
                    "R@5": 0.85,
                    "R@10": 0.90,
                    "R@20": 0.95,
                },
                {
                    "method": "Hybrid RRF (k=60)",
                    "n_queries": n_queries,
                    "R@1": r1,
                    "R@3": 0.95,
                    "R@5": 0.97,
                    "R@10": r10,
                    "R@20": 1.0,
                },
            ],
        }
    )


def test_load_panels_requires_both_json_files(tmp_path):
    vq_path = tmp_path / "retrieval_viquad_test.json"
    dm_path = tmp_path / "retrieval_domain_test.json"
    vq_path.write_text(_sample_json(2653, 4658, 0.7233, 0.9480), encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="retrieval_domain_test.json"):
        load_panels(vq_path, dm_path)


def test_render_recall_svg_from_json_files(tmp_path):
    vq_path = tmp_path / "retrieval_viquad_test.json"
    dm_path = tmp_path / "retrieval_domain_test.json"
    vq_path.write_text(_sample_json(2653, 4658, 0.7233, 0.9480), encoding="utf-8")
    dm_path.write_text(_sample_json(63, 216, 0.8254, 1.0), encoding="utf-8")

    vq, dm = load_panels(vq_path, dm_path)
    svg = render_recall_svg(vq, dm)
    assert svg.startswith("<svg ")
    assert "ViQuAD Public Test (N=2653, 4658 đoạn)" in svg
    assert "Miền Quy chế Test (N=63, 216 đoạn)" in svg
    assert "Hybrid RRF" in svg
    assert "94.8%" in svg
    assert "100.0%" in svg


def test_extract_panel_from_json(tmp_path):
    p = tmp_path / "domain.json"
    p.write_text(_sample_json(63, 216, 0.8254, 1.0), encoding="utf-8")
    panel = _extract_panel_from_json(p, "Miền Quy chế Test")
    assert panel["title"] == "Miền Quy chế Test (N=63, 216 đoạn)"
    assert panel["methods"]["BM25"] == [0.65, 0.80, 0.85, 0.90, 0.95]
    assert panel["methods"]["Hybrid RRF"][3] == 1.0
