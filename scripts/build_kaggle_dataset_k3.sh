#!/usr/bin/env bash
# Dựng thư mục Dataset Kaggle duy nhất cho các notebook 09, 08, 14, 15.
# Dùng: bash scripts/build_kaggle_dataset_k3.sh <thư_mục_đích> <username_kaggle> [thư_mục_best_model_của_A]
# Mã nguồn lấy từ commit HEAD (git archive) nên phải commit trước khi chạy. Không chứa gold_test.jsonl.
set -euo pipefail
OUT="${1:?thiếu thư mục đích}"; USER_KG="${2:?thiếu username Kaggle}"; CKPT="${3:-}"
[ -z "$(git status --porcelain src app configs scripts data/gold/gold_dev.jsonl)" ] || { echo "Có thay đổi chưa commit trong src/app/configs/scripts; commit trước." >&2; exit 1; }
[ ! -e "$OUT" ] || { echo "$OUT đã tồn tại; dùng thư mục mới." >&2; exit 1; }
mkdir -p "$OUT"
git archive HEAD src app configs scripts/build_index.py scripts/run_eval.py scripts/run_rag_final.py \
  data/domain/dhqghn_quy_che_dao_tao_dai_hoc_2014.pdf data/gold/gold_dev.jsonl data/splits/gold_split.json | tar -x -C "$OUT"
git rev-parse HEAD > "$OUT/COMMIT"
if [ -n "$CKPT" ]; then
  [ -f "$CKPT/qa_head.pt" ] || { echo "$CKPT không có qa_head.pt (cần thư mục best_model)." >&2; exit 1; }
  mkdir -p "$OUT/checkpoint/phobert_qa_lr5e-5_seed12"; cp -r "$CKPT" "$OUT/checkpoint/phobert_qa_lr5e-5_seed12/best_model"
fi
printf '{"title": "vi-qa-rag-final", "id": "%s/vi-qa-rag-final", "licenses": [{"name": "CC0-1.0"}]}\n' "$USER_KG" > "$OUT/dataset-metadata.json"
echo "commit: $(git rev-parse --short HEAD)"; grep '"top_k"' "$OUT/configs/rag_final.json"
[ ! -e "$OUT/data/gold/gold_test.jsonl" ] || { echo "LỖI: có gold_test.jsonl" >&2; exit 1; }
echo "Xong. Tạo/cập nhật dataset: kaggle datasets create -p \"$OUT\" --dir-mode zip  (hoặc upload thư mục trên web)"
