#!/usr/bin/env bash
# Dựng Dataset Kaggle cho notebooks/16 (lần chạy test duy nhất, Tuần 5 T2). Dataset phải để PRIVATE vì có gold_test.jsonl.
# Dùng: bash scripts/build_kaggle_dataset_test.sh <thư_mục_đích> <thư_mục_best_model_V2_của_A>
# Mã nguồn lấy từ commit HEAD (git archive, xuống dòng LF) nên phải commit trước khi chạy.
set -euo pipefail
OUT="${1:?thiếu thư mục đích}"; CKPT="${2:?thiếu thư mục best_model}"
# Checkpoint PhoBERT V2 chính thức (docs/results/qa_v2/README.md).
HEAD_SHA=9d322cc56b09f43526f29e6925db1d6f8950162c6d6b259291f46d4a90c078e3
BACKBONE_SHA=91da676e6e344893739a6b65aa251b11d82a390d3617ee12081edfcd4089fbf5
PATHS=(src configs scripts/build_index.py scripts/run_eval.py scripts/run_rag_final.py scripts/score_answers.py scripts/preflight_reader.py
  data/domain/dhqghn_quy_che_dao_tao_dai_hoc_2014.pdf data/gold/gold_dev.jsonl data/gold/gold_test.jsonl
  data/splits/gold_split.json docs/results/rag_v1_dev/rag_v1_dev_answers.jsonl
  docs/results/extractive_dev/extractive_dev_answers.jsonl
  docs/results/prompt_ablation_dev/prompt_ablation_unconstrained_answers.jsonl)
[ -z "$(git status --porcelain -- "${PATHS[@]}")" ] || { echo "Có thay đổi chưa commit trong các file đưa vào Dataset." >&2; exit 1; }
[ ! -e "$OUT" ] || { echo "$OUT đã tồn tại; dùng thư mục mới." >&2; exit 1; }
for pair in "qa_head.pt $HEAD_SHA" "model.safetensors $BACKBONE_SHA"; do
  set -- $pair
  got="$(sha256sum "$CKPT/$1" | cut -d' ' -f1)"
  [ "${got#\\}" = "$2" ] || { echo "$1 không khớp checkpoint V2 của A: $got" >&2; exit 1; }
done
mkdir -p "$OUT/checkpoint"
git -c core.autocrlf=false archive HEAD "${PATHS[@]}" | tar -x -C "$OUT"
git rev-parse HEAD > "$OUT/COMMIT"
cp -r "$CKPT" "$OUT/checkpoint/best_model"
echo "commit: $(git rev-parse --short HEAD)"
echo "Xong: $OUT (upload lên Kaggle ở chế độ Private)"
