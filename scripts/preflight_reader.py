"""Chạy bộ đọc PhoBERT trên toàn bộ chunk của kho Quy chế trước lần chạy test.

Chế độ trích xuất và B1 tách từ rồi căn lại vị trí ký tự cho từng đoạn truy hồi; một đoạn không căn được
sẽ làm cả lần chạy dừng. Lần chạy dev chỉ đi qua một phần kho, nên script này kiểm cả kho bằng một câu hỏi
cố định, không dùng câu hỏi của gold.

    python scripts/preflight_reader.py --checkpoint <best_model> --vncorenlp <thư mục>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROBE_QUESTION = "Điểm trung bình chung được tính như thế nào?"


def check_chunks(extract_fn, chunks: list[dict]) -> list[tuple[str, str]]:
    """Trả danh sách (mã đoạn, lỗi) của các đoạn mà `extract_fn` không xử lý được."""
    failed = []
    for chunk in chunks:
        try:
            extract_fn(PROBE_QUESTION, [{"id": chunk["id"], "text": chunk["text"]}])
        except Exception as exc:  # noqa: BLE001
            failed.append((chunk["id"], f"{type(exc).__name__}: {exc}"))
    return failed


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--vncorenlp", type=Path, default=ROOT / "data/raw/vncorenlp")
    p.add_argument("--chunks", type=Path, default=ROOT / "data/index/domain/chunks_meta.json")
    args = p.parse_args(argv)
    # VnCoreNLP đổi thư mục làm việc khi khởi động.
    checkpoint, vncorenlp, chunks_path = args.checkpoint.resolve(), args.vncorenlp.resolve(), args.chunks.resolve()
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))

    from src.extractive import load_extractive_reader, make_extract_fn

    failed = check_chunks(make_extract_fn(load_extractive_reader(checkpoint, vncorenlp)), chunks)
    for chunk_id, error in failed:
        print(f"LỖI {chunk_id}: {error}")
    print(f"preflight: {len(chunks) - len(failed)}/{len(chunks)} đoạn đọc được")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
