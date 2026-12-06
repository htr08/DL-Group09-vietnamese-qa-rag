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
| PhoBERT LR 5e-5 | 54.88 | 70.12 | 54.91 | 70.33 | 0.247951 | 72.63 | 65.42 | [68.80; 71.83] | [j212ro7f](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/j212ro7f) |

Tất cả kết quả tuned đều là kết quả in-sample trên tập Dev.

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

Tất cả kết quả tuned đều là kết quả in-sample trên tập Dev.

## Error analysis

- Tổng lỗi EM: 1248/2768 câu Dev.
- Toàn Dev: 725 wrong_span, 218 false_negative, 305 false_positive.
- Mẫu: 66 câu, seed 12, chia đều 22/22/22.
- [CSV phân tích (chưa xác nhận độc lập)](../viquad_66_error.csv): 66 dòng, 10 cột.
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

#### Bảng chéo: error_type × nhóm lỗi Bảng 5

| error_type | Sai biên span | Nhầm câu không có đáp án | Sai số liệu/thực thể hoặc ngữ nghĩa | Tổng |
|---|---:|---:|---:|---:|
| `wrong_span` | 14 | 0 | 8 | 22 |
| `false_negative` | 0 | 22 | 0 | 22 |
| `false_positive` | 0 | 12 | 10 | 22 |
| **Tổng** | **14** | **34** | **18** | **66** |

**Tiêu chí gộp Bảng 5:** Xếp theo `taxonomy_label`: các nhãn `span_extra_*` và `span_too_short` thuộc nhóm sai biên span; `false_refusal_*`, `gold_answerability_dispute` và `question_premise_mismatch` thuộc nhóm nhầm câu không có đáp án; các nhãn `wrong_*` thuộc nhóm sai số liệu/thực thể hoặc ngữ nghĩa. Riêng 6 mẫu mang nhãn `gold_context_ambiguity` hoặc `question_type_mismatch`, dùng `error_type` kết hợp `analysis_note`: 3 mẫu `wrong_span` vào nhóm sai số liệu/thực thể hoặc ngữ nghĩa, 2 mẫu `false_positive` và 1 mẫu `false_negative` vào nhóm nhầm câu không có đáp án. Nhóm thứ ba là phần mở rộng so với plan. Đây là ánh xạ phục vụ thống kê, không phải xác nhận nhãn độc lập.

Không thay đổi Gold hoặc kết quả đánh giá.
Không dùng Public Test hoặc Domain Test để tuning.
Tại thời điểm QA V2, experiment freeze chưa chốt. **Cập nhật Tuần 5:** Public Test đã chạy với ngưỡng chọn trên Dev; chưa có biên bản freeze trước Test. Xem [kết quả Tuần 5](../week5_public_test_A/README.md) và [hồ sơ thực nghiệm](../week5_public_test_A/reproducibility/provenance.md).

## So sánh mô hình

| Model / Seed | EM fixed 0 (%) | F1 fixed 0 (%) | EM tuned (%) | F1 tuned (%) | Threshold | F1 HasAns tuned (%) | F1 NoAns tuned (%) | Bootstrap 95% CI EM (%) | Bootstrap 95% CI F1 (%) | W&B eval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| PhoBERT V2 | 54.88 | 70.12 | 54.91 | 70.33 | 0.247951 | 72.63 | 65.42 | [53.07; 56.68] | [68.80; 71.83] | [j212ro7f](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/j212ro7f) · [record](metrics/A_v2_phobert_lr5e-5_seed12_nbest20/evaluation_record.json) · [summary](metrics/A_v2_phobert_lr5e-5_seed12_nbest20/summary.json) |
| XLM-R native subword | 50.04 | 62.59 | 49.89 | 63.10 | 0.562717 | 66.00 | 56.92 | [48.01; 51.77] | [61.44; 64.75] | [w5mdb297](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/w5mdb297) · [summary](xlmr_subword/evaluation/summary.json) · [predictions](xlmr_subword/evaluation/dev_predictions.jsonl) · [bootstrap CI](xlmr_subword/evaluation/bootstrap_ci.json) · [run linkage](xlmr_subword/run_linkage.json) |

PhoBERT V2 seed 12: bootstrap 95% CI EM [53.07; 56.68]%, F1 [68.80; 71.83]%. 10.000 lần lấy mẫu theo câu hỏi, seed 42; threshold tune trên Dev được giữ cố định.

XLM-R native subword: bootstrap 95% CI EM [48.01; 51.77]%, F1 [61.44; 64.75]%. 10.000 lần lấy mẫu percentile theo câu hỏi, seed 42; threshold 0.5627174377441406 được giữ cố định, không tune lại trong bootstrap.

### Bootstrap provenance: XLM-R native subword

- Bootstrap output: `xlmr_subword/evaluation/bootstrap_ci.json`.
- Bootstrap output SHA256: `b923b92e31bfa7a57694e621b5ea70ffbfad6cc3f58164cd74841a186b37a7ca`.
- Script: `../../../experiments/qa_v2/bootstrap_xlmr_ci.py`.
- Script SHA256: `f3c7246603669a0da6c17501e621c03dc12e9718a12ceead4f542b5fec686c89`.
- Predictions SHA256 (raw): `004f6741dcea056962b2a7051396fecf86bd9a7f673116f64c9ca0e8d2ddaa7b`.
- Summary SHA256 (raw): `cf11c04147217cf9024fdb9dcd70cea976d8344de7d66531fc3a8747ec7e46ee`.
- Gold SHA256 (normalized LF): `738c602183e11e718a736fe37595a43138e0b91dc6426b96bce084fa459b3568`.
- Gold được đọc từ working copy bên ngoài repository; không lưu đường dẫn máy cá nhân.
- Commit tại thời điểm tính: `445fc200c02cf1ffc613347d7d21a442afc900bb`.

Tất cả kết quả tuned đều là kết quả in-sample trên tập Dev.
Ngưỡng 0 là mốc đối chiếu, không phải kết quả Test.

PhoBERT V2: VnCoreNLP word segmentation + PhoBERT BPE.
XLM-R mới: native fast subword tokenizer, character offsets,
không dùng VnCoreNLP. Decoder dùng metadata theo từng subword.

Hai mô hình sử dụng cùng tập Train/Dev, LR 5e-5, seed 12, 3 epoch, batch size 8, gradient accumulation 2 và n-best 20. Hai báo cáo [Train](xlmr_subword/preprocessing/features/train_report.json) và [Dev](xlmr_subword/preprocessing/features/dev_report.json) xác nhận `max_length=256` và `doc_stride=128` của XLM-R native subword. Riêng metadata run `3gynf1gu` ghi `preprocessing_config_source: legacy_constants_unverified_by_feature_reports`; đây là giới hạn của metadata run gốc, không phủ nhận thông tin trong hai báo cáo. Preprocessing và decoder boundaries khác nhau, nên đây là so sánh hai pipeline, không phải ablation riêng biệt giữa các backbone.

### Baseline V2 cũ và giới hạn

| Model | Preprocessing | EM tuned (%) | F1 tuned (%) |
|---|---|---:|---:|
| XLM-R whitespace (lịch sử) | whitespace_no_vncorenlp; word-boundary decoder | 34.57 | 41.73 |
| PhoBERT NoSeg V2 | whitespace_no_vncorenlp; word-boundary decoder | 36.13 | 43.81 |
| XLM-R lịch sử (subword decoder) | Subword decoder, historical recipe | 48.48 | 61.82 |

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

Không dùng hai baseline whitespace cũ để kết luận
ưu thế của backbone PhoBERT hay tác động riêng của tách từ.
Kết quả XLM-R lịch sử chỉ để tham khảo.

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
- Notebook orchestration đã loại outputs: [original_v2.ipynb](../../../experiments/qa_v2/original_v2.ipynb) (33 code cells, không lưu outputs/execution counts).
- Notebook nguồn có outputs SHA256 `5ae860ff1639042f6a9ba100b881afedacbb5fe9ea78b3e2aaba591f2f4d038a`; bản clean trong repository SHA256 `e287673268526e7a1fda433d80bccca7d0f562e924879db1975656d482ef330a`.
- Import notebook vào Kaggle, bật GPU và Internet trong Settings; cấu hình secret `WANDB_API_KEY`, Java, quyền truy cập repo và ít nhất 15 GB trống.
- Notebook tự clone nhánh `feat/extractive-qa-pipeline`, checkout commit nền `1251e4b4ffae6401126abf58be2b9bc10e2c7541`, rồi xác nhận commit trước khi chạy.
- Notebook chứa driver cho LR grid, 3 seed (12/42/123), bootstrap CI 10.000 resamples, n-best decoder ablation (1/5/10/20), error analysis và B1 Domain Dev. Chạy tuần tự từ đầu; các cell xuất evidence ở cuối không huấn luyện lại.

### PhoBERT V2

Các lệnh chuẩn bị trong notebook:

    python -m pip install -r requirements.txt
    python -m pip install wandb
    python scripts/prepare_viquad_qa.py --overwrite
    python scripts/fix_answer_start.py

Notebook cell 12 tải VnCoreNLP tự động bằng `py_vncorenlp.download_model(save_dir=...)`. Nếu chạy preprocessing thủ công ngoài notebook, thực hiện:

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

**Giới hạn tái lập:** Notebook sử dụng Kaggle Dataset `hihung82/a-xlmr-subword-input`, trong đó features và Gold đã được tiền xử lý trước. Vì vậy, notebook tái lập bước training/evaluation nhưng không tự tái tạo preprocessing từ UIT-ViQuAD 2.0 gốc. Trên Kaggle, cần thêm dataset này qua mục Add Input. Nếu dựng lại dữ liệu, sử dụng `experiments/qa_v2/prepare_xlmr_subword.py` và đối chiếu `input_hashes.json` trước khi training.

**Notebook tái chạy training và evaluation:**

`experiments/qa_v2/xlmr_subword_rerun.ipynb`

Notebook sử dụng feature đã preprocessing và đóng băng trong Kaggle Dataset
`hihung82/a-xlmr-subword-input`. Trước khi chạy, notebook kiểm tra
SHA256 của input. Cần bật GPU và cấu hình `WANDB_API_KEY`.

Lưu ý: notebook này tái lập bước training/evaluation từ feature có sẵn,
không tự thực hiện preprocessing từ dữ liệu UIT-ViQuAD 2.0 gốc.
Quy trình preprocessing được mô tả riêng trong phần provenance bên dưới.

Chạy từ checkout hiện hành đã có `experiments/qa_v2/prepare_xlmr_subword.py`. Nếu cần tái tạo đúng môi trường mã nguồn lịch sử, giữ checkout hiện hành để truy cập driver và dùng checkout riêng của commit nền; commit nền không chứa driver này.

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

### Ghi log W&B cho XLM-R subword evaluation

Notebook tạo `RUN_GROUP` và thư mục output riêng cho mỗi lần chạy. Cell 4 chỉ gọi một lần `log_xlmr_subword_eval.py` (lấy từ nhánh PR hoặc `main`, đối chiếu SHA256 trước khi chạy; có thể chỉ định `QA_DRIVER_REF` nếu cần). Script tạo đúng một evaluation run và artifact có hậu tố run ID, lưu ID vào `evaluation/wandb_eval_run.json`. Cell 5 xác minh trực tiếp evaluation run ID và đúng một training run đã hoàn tất trong group hiện tại. Không ghi vào group hoặc artifact lịch sử.

Có thể ghi log thủ công từ thư mục gốc repository bằng:

```powershell
python experiments/qa_v2/log_xlmr_subword_eval.py --summary outputs/xlmr_subword/evaluation/summary.json --predictions outputs/xlmr_subword/evaluation/dev_predictions.jsonl --group A_QA_XLMR_SUBWORD_FIX_YOUR_UNIQUE_TIMESTAMP --output outputs/xlmr_subword/evaluation/wandb_eval_run.json
```

Lệnh sử dụng cấu hình W&B từ các biến môi trường `WANDB_API_KEY`, `WANDB_BASE_URL`, `WANDB_ENTITY` và `WANDB_PROJECT`.


### Hash xác minh artifact (SHA-256)

Quy ước: hash được tính trên byte UTF-8/LF của file. Các loại file
liên quan được cố định line ending LF bằng `.gitattributes`.

| Artifact | SHA256 | Kích thước notebook |
|---|---|---|
| `original_v2.ipynb` | `e287673268526e7a1fda433d80bccca7d0f562e924879db1975656d482ef330a` | 33 code cells / 34 cells |
| `xlmr_subword_rerun.ipynb` | `ea60090a367cd7ddb75ede2f30843882436dd39d6fff802b3aea834db25d0ee2` | 6 code cells / 7 cells |
| `bootstrap_xlmr_ci.py` | `f3c7246603669a0da6c17501e621c03dc12e9718a12ceead4f542b5fec686c89` | |
| `log_xlmr_subword_eval.py` | `424fd963185a4fdf9f48cc61df1cc9e1310ecde89b65262e9041e45eae90f22f` | |
| `bootstrap_ci.json` | `b923b92e31bfa7a57694e621b5ea70ffbfad6cc3f58164cd74841a186b37a7ca` | UTF-8/LF |
