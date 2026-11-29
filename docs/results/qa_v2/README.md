# QA rerun V2 — 26/11/2026

PhoBERT V2, LR 5e-5, seed 12: Dev EM 54.9133%, F1 70.3350%, threshold 0.2479505539; [W&B evaluation j212ro7f](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/j212ro7f).

- QA head SHA256: `9d322cc56b09f43526f29e6925db1d6f8950162c6d6b259291f46d4a90c078e3`
- Backbone SHA256: `91da676e6e344893739a6b65aa251b11d82a390d3617ee12081edfcd4089fbf5`
- Git commit: `1251e4b4ffae6401126abf58be2b9bc10e2c7541`
- Evaluation run ID không phải training run ID.
- Dev: 2.768 câu. Best epoch: 3.

## Learning-rate grid

| Model / Seed | EM fixed 0 (%) | F1 fixed 0 (%) | EM tuned (%) | F1 tuned (%) | Threshold | F1 HasAns tuned (%) | F1 NoAns tuned (%) | Bootstrap 95% CI F1 (%) | W&B eval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PhoBERT LR 2e-5 | 51.05 | 66.17 | 51.19 | 66.23 | -0.076855 | 71.71 | 54.54 | Chưa tính | [y3uf1ks9](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/y3uf1ks9) |
| PhoBERT LR 3e-5 | 52.31 | 67.04 | 54.01 | 67.98 | -1.430056 | 67.90 | 68.14 | Chưa tính | [4gpwf2ba](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/4gpwf2ba) |
| PhoBERT LR 5e-5 | 54.88 | 70.12 | 54.91 | 70.33 | 0.247951 | 72.63 | 65.42 |[68.80; 71.83]| [j212ro7f](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/j212ro7f) |

Tat ca ket qua tuned deu la in-sample tren Dev.

## Seed stability

- Seeds: [12, 42, 123].
- EM mean +/- sample std: 55.4311 +/- 0.5647%.
- F1 mean +/- sample std: 70.0109 +/- 0.4044%.
- Bootstrap: 10.000 resamples, seed 42, đơn vị câu hỏi.
- Xem JSON evidence và thư mục metrics.

## B1 Domain Dev

30 câu, BM25 216 chunks, Top-3, checkpoint V2.

| Threshold | EM (%) | F1 (%) |
|---|---:|---:|
| 0 | 63.33 | 78.98 |
| 1.17805576 | 66.67 | 85.28 |

Threshold Domain Dev được tune riêng, kết quả tuned là in-sample.

## Error analysis

- Tổng lỗi EM: 1248/2768 câu Dev.
- Toàn Dev: 725 wrong_span, 218 false_negative, 305 false_positive.
- Mẫu: 66 câu, seed 12, chia đều 22/22/22.
- [CSV chính thức](../viquad_66_error.csv): 66 dòng, 10 cột.
- 8 trường dữ liệu nguồn, taxonomy_label và analysis_note.
- 66 mẫu có phân loại và giải thích.
- 18 mẫu cần xem xét Gold; xem [danh sách](gold_checks.md).
- Nhãn phân tích chưa có xác nhận độc lập.
- Mẫu không đại diện cho phân bố lỗi toàn Dev.
- Audit: [audit_summary.json](audit_summary.json).

### SHA256

- CSV gốc do script xuất: `66_dev_errors_to_review.csv`
  `ddf886965c7bb44854bdff0ed9cf6e91f731dc6b23eeec655d0c333eba3c900f`
- CSV phân tích 10 cột, SHA256 trên UTF-8/LF:
  `7477a491094462f648a845a782347b63db8220a41dead2f4dcc97d889ffdf926`

Checksum đầu vào và đầu ra khác nhau do cấu trúc CSV.
Đã đối chiếu 8 trường dữ liệu của toàn bộ 66 mẫu.
Hash CSV phân tích được tính sau chuẩn hóa LF. Hash artifact gốc vẫn tính trên byte nguyên bản.

### Phân bố taxonomy

| Taxonomy | Số mẫu |
|---|---:|
| false_refusal_descriptive | 5 |
| false_refusal_factoid | 13 |
| gold_answerability_dispute | 7 |
| gold_context_ambiguity | 3 |
| question_premise_mismatch | 6 |
| question_type_mismatch | 3 |
| span_extra_clause | 4 |
| span_extra_modifier | 5 |
| span_too_short | 5 |
| wrong_actor_or_entity | 4 |
| wrong_entity_or_relation | 5 |
| wrong_event_or_scope | 2 |
| wrong_event_or_semantics | 2 |
| wrong_time_reference | 2 |
| **Tổng** | **66** |

Không thay đổi Gold hoặc kết quả đánh giá.
Không dùng Public Test hoặc Domain Test để tuning.
Experiment freeze chưa chốt.

## So sánh mô hình

| Model / Seed | EM fixed 0 (%) | F1 fixed 0 (%) | EM tuned (%) | F1 tuned (%) | Threshold | F1 HasAns tuned (%) | F1 NoAns tuned (%) | Bootstrap 95% CI F1 (%) | W&B eval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PhoBERT V2 | 54.88 | 70.12 | 54.91 | 70.33 | 0.247951 | 72.63 | 65.42 |[68.80; 71.83]| [j212ro7f](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/j212ro7f) |
| XLM-R native subword | 50.04 | 62.59 | 49.89 | 63.10 | 0.562717 | 66.00 | 56.92 | Chưa tính | [w5mdb297](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/w5mdb297) |

PhoBERT V2 seed 12: bootstrap 95% CI EM [53.07; 56.68]%, F1 [68.80; 71.83]%. 10.000 resamples theo cau hoi, seed 42; threshold da tune duoc giu co dinh khi bootstrap.

Ket qua tuned la in-sample tren chinh ViQuAD Dev.
Threshold 0 la moc doi chieu, khong phai ket qua Test.

PhoBERT V2: VnCoreNLP word segmentation + PhoBERT BPE.
XLM-R moi: native fast subword tokenizer, character offsets,
khong dung VnCoreNLP. Decoder dung metadata theo tung subword.

Hai mo hinh dung cung Train/Dev, LR 5e-5, seed 12,
3 epoch, batch 8, GA 2, max length 256, stride 128,
n-best 20. Preprocessing va decoder boundaries van khac nhau,
nen day la so sanh hai pipeline, khong phai isolated backbone ablation.

### Baseline V2 cu va gioi han

| Model | Preprocessing | EM tuned (%) | F1 tuned (%) |
|---|---|---:|---:|
| XLM-R V2 cu | whitespace_no_vncorenlp; word-boundary decoder | 34.57 | 41.73 |
| PhoBERT NoSeg V2 | whitespace_no_vncorenlp; word-boundary decoder | 36.13 | 43.81 |
| XLM-R lich su | Subword decoder, historical recipe | 48.48 | 61.82 |

XLM-R/NoSeg cu co 1.072/1.886 cau answerable Dev unalignable.
XLM-R moi con 70/1.886; Train con 727 unalignable va
1 not_covered. Cac nhan khong align duoc bi ignore trong loss.

Khong dung hai baseline whitespace cu de ket luan
uu the cua backbone PhoBERT hay tac dong rieng cua tach tu.
Ket qua XLM-R lich su chi de tham khao.

XLM-R native subword: best epoch 3.

## N-best ablation

| N-best | EM fixed (%) | F1 fixed (%) | EM tuned (%) | F1 tuned (%) |
|---|---:|---:|---:|---:|
| 1 | 54.55 | 69.00 | 54.52 | 69.14 |
| 5 | 54.88 | 70.12 | 54.91 | 70.33 |
| 10 | 54.88 | 70.12 | 54.91 | 70.33 |
| 20 | 54.88 | 70.12 | 54.91 | 70.33 |

Cùng checkpoint PhoBERT V2.
Kết quả n-best 5, 10 và 20 giống nhau trên Dev.

## Giới hạn evidence

- Các ID W&B trong bảng là evaluation run ID.
- Training run IDs: xem [W&B inventory](wandb_runs.md).
- Các thí nghiệm lịch sử thiếu log được ghi nhận riêng.
- Không trộn metrics từ các checkpoint khác nhau.


W&B: [Danh sách evaluation run](wandb_runs.md).


## Tái lập thực nghiệm V2

- Commit nền: `1251e4b4ffae6401126abf58be2b9bc10e2c7541`.
- [Nguồn gốc mã](../../../experiments/qa_v2/source_provenance.json).
- Import notebook vào Kaggle, bật GPU và Internet trong Settings.
- Cấu hình secret WANDB_API_KEY, Java, quyền truy cập repo và ít nhất 15 GB trống.
- Giữ nguyên notebook gốc đã loại bỏ outputs.
- Chạy từ đầu đến cell xuất evidence chính; bỏ qua các cell tải/chia nhỏ ZIP sau đó.

### PhoBERT V2

Các lệnh chuẩn bị trong notebook:

    python -m pip install -r requirements.txt
    python -m pip install wandb
    python scripts/prepare_viquad_qa.py --overwrite
    python scripts/fix_answer_start.py

Tải VnCoreNLP theo notebook, sau đó:

    python scripts/preprocess_qa.py --splits train dev
    python -m pytest -q

Notebook chứa driver training, evaluation, ghi W&B,
LR grid, 3 seed, bootstrap, decoder ablation, error analysis
và B1 Domain Dev.

Train: 25.686 câu. Dev: 2.768 câu.
Không chạy Test trong quá trình tuning.

Baseline whitespace cũ:
[prepare_baseline_v2.py](../../../experiments/qa_v2/prepare_baseline_v2.py).

### XLM-R native subword

Dùng checkout riêng tại commit nền và chép
prepare_xlmr_subword.py từ PR vào experiments/qa_v2/.

    python experiments/qa_v2/prepare_xlmr_subword.py --self-test

    python experiments/qa_v2/prepare_xlmr_subword.py --input-dir data/processed/viquad --output-dir data/processed/qa_features_xlmr_subword

Lệnh huấn luyện:

    python -m src.train_qa --model_name xlm-roberta-base --train_file data/processed/qa_features_xlmr_subword/train.jsonl --dev_file data/processed/qa_features_xlmr_subword/dev.jsonl --gold_file data/processed/viquad/dev.jsonl --output_dir outputs/xlmr_subword --epochs 3 --batch_size 8 --gradient_accumulation_steps 2 --learning_rate 5e-5 --lr_label 5e-5 --weight_decay 0.01 --warmup_ratio 0.1 --max_grad_norm 1.0 --max_answer_length 30 --null_threshold 0.0 --patience 2 --seed 12 --num_workers 0

Lệnh đánh giá:

    python scripts/eval_qa_nbest.py --split dev --checkpoint outputs/xlmr_subword/best_model --features data/processed/qa_features_xlmr_subword/dev.jsonl --gold data/processed/viquad/dev.jsonl --dev-titles data/splits/viquad_dev_titles.txt --output-dir outputs/xlmr_subword/evaluation --batch-size 8 --n-best 20 --max-answer-length 30 --device cuda

W&B entity: nhom09-vi-qa-rag.
Project: vi-qa-rag.
Group: A_QA_XLMR_SUBWORD_FIX.
Training: 3gynf1gu. Evaluation: w5mdb297.
Lần đánh giá gốc ghi W&B qua driver ngoài script.

Đối chiếu input hashes và kết quả tại
[xlmr_subword](xlmr_subword/).

Checkpoint PhoBERT V2 lưu ngoài repo:
A_OFFICIAL_PHOBERT_CHECKPOINT.zip.

Giới hạn: tokenizer revision XLM-R chưa pin.
Không bảo đảm tái huấn luyện cho trọng số giống từng byte.
Không commit model weights hoặc feature Train.
