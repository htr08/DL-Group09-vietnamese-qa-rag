"""Vẽ biểu đồ Recall@k cho hai kho kiểm thử (ViQuAD Public Test và Miền Quy chế Test).

Mục tiêu: đáp ứng hạng mục Tuần 5 T4 ("hình Recall@k") và review PR #40.
Đọc số liệu từ `docs/results/retrieval_viquad_test.json` và `docs/results/retrieval_domain_test.json`
nếu tệp tồn tại; nếu chạy trên nhánh tách biệt chưa merge PR #41/#42 thì dùng snapshot đã xác minh.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
KS = [1, 3, 5, 10, 20]

# Snapshot đối chiếu từ PR #42 (commit 9bc633f) và PR #41 (commit 0554fc1)
FALLBACK_SERIES: Dict[str, Dict[str, Any]] = {
    "viquad_test": {
        "title": "ViQuAD Public Test (N=2.653, 4.658 đoạn)",
        "methods": {
            "BM25": [0.6517, 0.8017, 0.8440, 0.8888, 0.9197],
            "Dense (BGE-M3)": [0.6691, 0.8240, 0.8726, 0.9205, 0.9476],
            "Hybrid RRF (k=15)": [0.7233, 0.8654, 0.9088, 0.9480, 0.9725],
            "Hybrid + Rerank": [0.7230, 0.8643, 0.9080, 0.9484, 0.9725],
        },
    },
    "domain_test": {
        "title": "Miền Quy chế Test (N=63, 216 đoạn)",
        "methods": {
            "BM25": [0.7143, 0.8889, 0.9365, 0.9524, 1.0000],
            "Dense (BGE-M3)": [0.7302, 0.9683, 0.9683, 0.9841, 0.9841],
            "Hybrid RRF (k=60)": [0.8254, 0.9683, 0.9683, 1.0000, 1.0000],
            "Hybrid + Rerank": [0.8254, 0.9683, 0.9683, 1.0000, 1.0000],
        },
    },
}

STYLES = [
    ("BM25", "#4e79a7", "none", "2.2"),
    ("Dense (BGE-M3)", "#f28e2b", "none", "2.2"),
    ("Hybrid RRF", "#59a14f", "none", "2.8"),
    ("Hybrid + Rerank", "#e15759", "5,4", "2.0"),
]


def _extract_panel_from_json(path: Path, title_prefix: str) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    methods: Dict[str, List[float]] = {}
    n_queries = 0
    for row in data.get("results", []):
        m_name = row["method"]
        if m_name.startswith("Hybrid RRF"):
            key = "Hybrid RRF"
        elif m_name.startswith("Hybrid + Rerank"):
            key = "Hybrid + Rerank"
        else:
            key = m_name
        methods[key] = [float(row[f"R@{k}"]) for k in KS]
        n_queries = int(row.get("n_queries", n_queries))
    n_chunks = data.get("n_chunks", "?")
    return {
        "title": f"{title_prefix} (N={n_queries}, {n_chunks} đoạn)",
        "methods": methods,
    }


def _normalize_fallback(raw: Mapping[str, Any]) -> Dict[str, Any]:
    methods = {}
    for m_name, vals in raw["methods"].items():
        if m_name.startswith("Hybrid RRF"):
            key = "Hybrid RRF"
        elif m_name.startswith("Hybrid + Rerank"):
            key = "Hybrid + Rerank"
        else:
            key = m_name
        methods[key] = vals
    return {"title": raw["title"], "methods": methods}


def render_recall_svg(viquad_panel: Mapping[str, Any], domain_panel: Mapping[str, Any]) -> str:
    """Sinh SVG hai khung so sánh Recall@k trên ViQuAD Test và Quy chế Test."""
    width, height = 960, 440
    y_min, y_max = 0.60, 1.02
    plot_top, plot_bottom = 85, 345
    panel_boxes = [
        (75, 445, viquad_panel),
        (535, 905, domain_panel),
    ]

    def _y(val: float) -> float:
        ratio = (val - y_min) / (y_max - y_min)
        return plot_bottom - ratio * (plot_bottom - plot_top)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        '  <title id="title">Biểu đồ Recall@k trên hai kho kiểm thử (ViQuAD Test và Miền Quy chế Test)</title>',
        '  <desc id="desc">So sánh BM25, Dense BGE-M3, Hybrid RRF và Hybrid + Rerank theo các mức k = 1, 3, 5, 10, 20.</desc>',
        f'  <rect width="{width}" height="{height}" fill="#ffffff"/>',
        '  <text x="480" y="30" text-anchor="middle" font-family="Arial, sans-serif" font-size="19" font-weight="700" fill="#1f2328">Recall@k trên tập kiểm thử (Bảng 2)</text>',
    ]

    for x_left, x_right, panel in panel_boxes:
        cx = (x_left + x_right) / 2.0
        parts.append(
            f'  <text x="{cx:.1f}" y="62" text-anchor="middle" font-family="Arial, sans-serif" font-size="14" font-weight="700" fill="#333">{panel["title"]}</text>'
        )
        # Lưới ngang 60%, 70%, 80%, 90%, 100%
        for tick in (0.60, 0.70, 0.80, 0.90, 1.00):
            yy = _y(tick)
            parts.append(f'  <line x1="{x_left}" y1="{yy:.1f}" x2="{x_right}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
            parts.append(f'  <text x="{x_left - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="11" fill="#555">{int(round(tick * 100))}%</text>')

        parts.append(f'  <line x1="{x_left}" y1="{plot_top}" x2="{x_left}" y2="{plot_bottom}" stroke="#444" stroke-width="1.3"/>')
        parts.append(f'  <line x1="{x_left}" y1="{plot_bottom}" x2="{x_right}" y2="{plot_bottom}" stroke="#444" stroke-width="1.3"/>')

        xs = [x_left + (i * (x_right - x_left) / (len(KS) - 1)) for i in range(len(KS))]
        for x_pos, k_val in zip(xs, KS):
            parts.append(f'  <line x1="{x_pos:.1f}" y1="{plot_bottom}" x2="{x_pos:.1f}" y2="{plot_bottom + 5}" stroke="#444" stroke-width="1"/>')
            parts.append(f'  <text x="{x_pos:.1f}" y="{plot_bottom + 20}" text-anchor="middle" font-family="Arial, sans-serif" font-size="11" fill="#333">R@{k_val}</text>')

        for m_label, color, dash, sw in STYLES:
            vals = panel["methods"].get(m_label)
            if not vals:
                continue
            pts = " ".join(f"{x_pos:.1f},{_y(v):.1f}" for x_pos, v in zip(xs, vals))
            dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
            parts.append(f'  <polyline fill="none" stroke="{color}" stroke-width="{sw}"{dash_attr} points="{pts}"/>')
            for x_pos, v in zip(xs, vals):
                parts.append(f'  <circle cx="{x_pos:.1f}" cy="{_y(v):.1f}" r="3.5" fill="{color}"/>')

        # Nhãn giá trị R@1 và R@10 cho Hybrid để dễ đọc nhanh
        h_vals = panel["methods"].get("Hybrid RRF")
        if h_vals:
            parts.append(f'  <text x="{xs[0] + 6:.1f}" y="{_y(h_vals[0]) - 8:.1f}" font-family="Arial, sans-serif" font-size="11" font-weight="700" fill="#2e6b27">{h_vals[0]*100:.1f}%</text>')
            parts.append(f'  <text x="{xs[3]:.1f}" y="{_y(h_vals[3]) - 10:.1f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="11" font-weight="700" fill="#2e6b27">{h_vals[3]*100:.1f}%</text>')

    # Chú giải (Legend) phía dưới
    legend_y = 402
    legend_x_starts = [165, 345, 540, 710]
    for (m_label, color, dash, sw), lx in zip(STYLES, legend_x_starts):
        dash_attr = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        parts.append(f'  <line x1="{lx}" y1="{legend_y}" x2="{lx + 26}" y2="{legend_y}" stroke="{color}" stroke-width="{sw}"{dash_attr}/>')
        parts.append(f'  <circle cx="{lx + 13}" cy="{legend_y}" r="3.5" fill="{color}"/>')
        parts.append(f'  <text x="{lx + 34}" y="{legend_y + 4}" font-family="Arial, sans-serif" font-size="12" fill="#222">{m_label}</text>')

    parts.append("</svg>\n")
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description="Sinh biểu đồ Recall@k SVG cho hai kho kiểm thử.")
    parser.add_argument("--viquad-json", type=Path, default=ROOT / "docs" / "results" / "retrieval_viquad_test.json")
    parser.add_argument("--domain-json", type=Path, default=ROOT / "docs" / "results" / "retrieval_domain_test.json")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "results" / "test_week5" / "retrieval_recall_test_curves.svg")
    args = parser.parse_args()

    viquad_panel = (
        _extract_panel_from_json(args.viquad_json, "ViQuAD Public Test")
        if args.viquad_json.exists()
        else _normalize_fallback(FALLBACK_SERIES["viquad_test"])
    )
    domain_panel = (
        _extract_panel_from_json(args.domain_json, "Miền Quy chế Test")
        if args.domain_json.exists()
        else _normalize_fallback(FALLBACK_SERIES["domain_test"])
    )

    svg = render_recall_svg(viquad_panel, domain_panel)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(svg, encoding="utf-8", newline="\n")
    print(f"→ Đã lưu biểu đồ: {args.out}")


if __name__ == "__main__":
    main()
