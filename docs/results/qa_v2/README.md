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
- 8 trường dữ liệu nguồn, `taxonomy_label` và `analysis_note` trong CSV phân tích.
- Các nhãn phân tích do thành viên A chuẩn bị sau khi xuất mẫu ngày 26/11/2026, có sử dụng ChatGPT hỗ trợ phân loại; chưa có nhật ký gán nhãn theo từng dòng và chưa được xác nhận độc lập.
- CSV review gốc vẫn có `review_status=PENDING`, `manual_label` và `manual_notes` rỗng ở 66/66 dòng. Đây không phải 66 nhãn manual đã duyệt.
- Xem [nguồn gốc nhãn và quy trình phân loại](annotation_provenance.md).
- 18 mẫu cần xem xét Gold; xem [danh sách](gold_checks.md).
- Mẫu không đại diện cho phân bố lỗi toàn Dev.
- Audit: [audit_summary.json](audit_summary.json).

### Evidence artifacts

- Dev predictions: `provenance/dev_predictions.jsonl`
  SHA256: `ac2b68e5c170b215ffd661ba048f95f757e80039ed4a82e9abe922640546ec28`.
- W&B artifact: `A_v2_phobert_lr5e-5_seed12_nbest20:v0`.
  Artifact được lưu trên W&B, không nằm trong Git repository.
- CSV export: `provenance/66_dev_errors_to_review.csv`
  SHA256: `b8b16700d163f16386a347136fc615e2a4d560227d14dfb93801b7d33ebd2e45`.
- Analysis CSV: `../viquad_66_error.csv`
  SHA256: `7477a491094462f648a845a782347b63db8220a41dead2f4dcc97d889ffdf926`.
- Canonical evaluation/summary JSON files: xem [metrics index](metrics/README.md). Các bản JSON trùng byte đã được loại khỏi repository; index trỏ tới bản canonical còn giữ.

CSV export trong ZIP evidence gốc có SHA256 `ddf886965c7bb44854bdff0ed9cf6e91f731dc6b23eeec655d0c333eba3c900f` (UTF-8 BOM + CRLF). Bản trong Git có SHA256 `b8b16700d163f16386a347136fc615e2a4d560227d14dfb93801b7d33ebd2e45` (UTF-8 không BOM + LF). Đã so sánh 66 dòng và toàn bộ giá trị của 11 cột: nội dung bản ghi giống nhau sau chuẩn hóa encoding/line endings; hash byte thô khác nhau do định dạng văn bản.

### SHA256

- CSV gốc do script xuất: `66_dev_errors_to_review.csv`
  `b8b16700d163f16386a347136fc615e2a4d560227d14dfb93801b7d33ebd2e45`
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

### Ánh xạ 14 taxonomy về các nhóm lỗi Extractive QA trong Bảng 5 của plan

| Nhóm lỗi Bảng 5 | Taxonomy được gộp | Số mẫu |
|---|---|---:|
| Extractive: sai biên span | `span_extra_clause` (4), `span_extra_modifier` (5), `span_too_short` (5) | 14 |
| Extractive: nhầm câu không có đáp án | `false_refusal_descriptive` (5), `false_refusal_factoid` (13), `gold_answerability_dispute` (7), `gold_context_ambiguity` (1), `question_premise_mismatch` (6), `question_type_mismatch` (2) | 34 |
| Extractive: sai số liệu/thực thể | `gold_context_ambiguity` (2), `question_type_mismatch` (1), `wrong_actor_or_entity` (4), `wrong_entity_or_relation` (5), `wrong_event_or_scope` (2), `wrong_event_or_semantics` (2), `wrong_time_reference` (2) | 18 |
| **Tổng** | **14 taxonomy labels** | **66** |

Đây là ánh xạ thống kê phục vụ Bảng 5, không phải kết luận đã adjudicate từng nhãn. `gold_context_ambiguity` và `question_type_mismatch` được chia giữa hai nhóm theo `error_type`/diễn giải của mẫu; nhóm thứ ba mở rộng mô tả của plan để chứa lỗi ngữ nghĩa liên quan.

Không thay đổi Gold hoặc kết quả đánh giá.
Không dùng Public Test hoặc Domain Test để tuning.
Experiment freeze chưa chốt.

## So sánh mô hình

| Model / Seed | EM fixed 0 (%) | F1 fixed 0 (%) | EM tuned (%) | F1 tuned (%) | Threshold | F1 HasAns tuned (%) | F1 NoAns tuned (%) | Bootstrap 95% CI F1 (%) | W&B eval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PhoBERT V2 | 54.88 | 70.12 | 54.91 | 70.33 | 0.247951 | 72.63 | 65.42 |[68.80; 71.83]| [j212ro7f](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/j212ro7f) · [record](metrics/A_v2_phobert_lr5e-5_seed12_nbest20/evaluation_record.json) · [summary](metrics/A_v2_phobert_lr5e-5_seed12_nbest20/summary.json) |
| XLM-R native subword | 50.04 | 62.59 | 49.89 | 63.10 | 0.562717 | 66.00 | 56.92 | Chưa tính | [w5mdb297](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/w5mdb297) · [record](metrics/A_v2_xlmr_lr5e-5_seed12_nbest20/evaluation_record.json) |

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

Với XLM-R/NoSeg cũ, chưa có preprocessing report được lưu
trong repository để xác minh số lượng câu answerable Dev
không align được. Vì vậy, không sử dụng số liệu này làm
evidence định lượng.

XLM-R native subword:
- Dev: 70/1.886 câu answerable unalignable.
- Train: 727 unalignable và 1 not_covered.
- Nguồn: `xlmr_subword/preprocessing/features/dev_report.json`
  và `xlmr_subword/preprocessing/features/train_report.json`.

Các nhãn không align được bị ignore trong loss.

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
- [Nguồn gốc mã và notebook](../../../experiments/qa_v2/source_provenance.json).
- Notebook orchestration đã loại outputs: [original_v2.ipynb](../../../experiments/qa_v2/original_v2.ipynb) (45 code cells, không lưu outputs/execution counts).
- Notebook nguồn có outputs SHA256 `5ae860ff1639042f6a9ba100b881afedacbb5fe9ea78b3e2aaba591f2f4d038a`; bản clean trong repository SHA256 `e1fe1e41c59a845ca7a91d8e50f558b56777e02932c92e45c18e47bef3a643af`.
- Import notebook vào Kaggle, bật GPU và Internet trong Settings; cấu hình secret `WANDB_API_KEY`, Java, quyền truy cập repo và ít nhất 15 GB trống.
- Notebook tự clone nhánh `feat/extractive-qa-pipeline`, checkout commit nền `1251e4b4ffae6401126abf58be2b9bc10e2c7541`, rồi xác nhận commit trước khi chạy.
- Notebook chứa driver cho LR grid, 3 seed (12/42/123), bootstrap CI 10.000 resamples, n-best decoder ablation (1/5/10/20), error analysis và B1 Domain Dev. Chạy tuần tự từ đầu; các cell xuất evidence ở cuối không huấn luyện lại.

### PhoBERT V2

Các lệnh chuẩn bị trong notebook:

    python -m pip install -r requirements.txt
    python -m pip install wandb
    python scripts/prepare_viquad_qa.py --overwrite
    python scripts/fix_answer_start.py

Notebook cell 17 tải VnCoreNLP tự động bằng `py_vncorenlp.download_model(save_dir=...)`. Nếu chạy preprocessing thủ công ngoài notebook, thực hiện:

    python -c "import py_vncorenlp; py_vncorenlp.download_model(save_dir='data/raw/vncorenlp')"
    python scripts/preprocess_qa.py --splits train dev
    python -m pytest -q

Notebook chứa driver training, evaluation, ghi W&B,
LR grid, 3 seed, bootstrap, decoder ablation, error analysis
và B1 Domain Dev.

Train: 25.686 câu. Dev: 2.768 câu.
Không chạy Test trong quá trình tuning.

Baseline whitespace cũ dùng helper [prepare_baseline_v2.py](../../../experiments/qa_v2/prepare_baseline_v2.py). Script yêu cầu đủ ba tham số `--root`, `--model`, `--output`; ví dụ chạy từ thư mục gốc repository:

    python experiments/qa_v2/prepare_baseline_v2.py --root . --model xlm-roberta-base --output data/processed/qa_features_xlmr_whitespace
    python experiments/qa_v2/prepare_baseline_v2.py --root . --model vinai/phobert-base --output data/processed/qa_features_phobert_noseg

Đây là bước tạo features cho các baseline lịch sử, không thay thế pipeline PhoBERT V2 hoặc XLM-R native subword hiện hành.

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

**Giới hạn provenance cần giữ rõ:** metadata của run ghi base commit `1251e4b4ffae6401126abf58be2b9bc10e2c7541`, nhưng commit đó không chứa `prepare_xlmr_subword.py`. Driver preprocessing được cung cấp ngoài checkout và lưu trong evidence tại `preprocessing/prepare_xlmr_subword.py`; SHA256 sau chuẩn hóa LF là `723deed00cd420be83c9392dfb5ab7f724c7db3e2b6c6e375c4183579c131175`. Bản hiện có trong repository tại `experiments/qa_v2/prepare_xlmr_subword.py` có nội dung giống sau chuẩn hóa line endings. Vì vậy, chỉ checkout commit `1251e4b` là chưa đủ để tái lập preprocessing XLM-R subword; cần dùng thêm driver đã lưu trong PR này. Chi tiết nằm trong [run linkage](xlmr_subword/run_linkage.json).

Đối chiếu input hashes và kết quả tại
[xlmr_subword](xlmr_subword/).

Checkpoint PhoBERT V2 lưu ngoài repo:
A_OFFICIAL_PHOBERT_CHECKPOINT.zip.

Giới hạn: tokenizer revision XLM-R chưa pin.
Không bảo đảm tái huấn luyện cho trọng số giống từng byte.
Không commit model weights hoặc feature Train.
