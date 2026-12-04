# Tiến độ A — Extractive QA

| Hạng mục | Trạng thái |
|---|---|
| Chia ViQuAD Train/Dev theo title | Hoàn thành; 13 title Dev, không trùng context Train/Dev |
| EDA, xử lý answer offsets | Đã thực hiện; xem `docs/qa_week2_A_evidence.md` |
| PhoBERT preprocessing và QA head | Đã triển khai, có kiểm thử |
| Huấn luyện và đánh giá PhoBERT | V2: LR 5e-5, seed 12, epoch 3; **EM 54.91%, F1 70.33%**; W&B j212ro7f |
| Gold miền ứng dụng | A viết 33 câu và gán nhãn 33 câu của B; **30 Dev / 70 Test** có trong repo và là bản Gold chính thức |
| B1 — BM25 + PhoBERT | V2: 216 chunks, Top-3, 30 Domain Dev; threshold 0: EM 63.33%, F1 78.98%; tuned: EM 66.67%, F1 85.28% |

Kết quả chi tiết PhoBERT: `docs/results/qa_week3_A_training_summary.md`. Chỉ dùng Dev để chọn tham số, không dùng Public Test hoặc Domain Test.

## Cập nhật evidence Tuần 4 (lịch sử)

- PhoBERT **3 seed Legacy Recipe**: F1 **70,52 ± 0,83%**; đây là nhóm run độc lập, không thay checkpoint B1.
- XLM-R subword decoder: **EM 48,48%, F1 61,82%**; PhoBERT NoSeg GoldBoundary v3: **EM 36,31%, F1 43,04%** (có thay đổi preprocessing/align ngoài segmentation).
- B1 trên Domain Dev: **216 chunks**, EM **70,00%**, F1 **86,73%**. Không có kết quả Domain Test; Gold 30 Dev / 70 Test là bản chính thức
- ViQuAD checkpoint lịch sử đánh giá lại: EM **55,24%**, F1 **70,10%** (CI F1 [68,51%; 71,64%]); chênh kết quả Tuần 3 **chưa xác định nguyên nhân**.

Chi tiết các kết quả, nguồn file và caveats ở `docs/results/qa_week4_A_progress.md`.

## Kết quả QA V2 hiện hành — 26/11/2026

| Thí nghiệm | EM (%) | F1 (%) | Vai trò |
|---|---:|---:|---|
| PhoBERT V2, LR 5e-5, seed 12 | 54.91 | 70.33 | Kết quả PhoBERT chính |
| XLM-R native subword, seed 12 | 49.89 | 63.10 | Pipeline XLM-R hiện hành |
| B1 Domain Dev, threshold 0 | 63.33 | 78.98 | Mốc đối chiếu |
| B1 Domain Dev, threshold tuned | 66.67 | 85.28 | Dev-tuned, in-sample |

PhoBERT 3 seed (12/42/123):
EM 55.43 +/- 0.56%;
F1 70.01 +/- 0.40%.

W&B PhoBERT evaluation: [j212ro7f](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/j212ro7f). XLM-R native subword evaluation: [w5mdb297](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/w5mdb297).

### Baseline lịch sử — không phải kết quả chính hiện hành

| Pipeline lịch sử | EM (%) | F1 (%) | Ghi chú |
|---|---:|---:|---|
| XLM-R V2 cũ, whitespace + word-boundary decoder | 34.57 | 41.73 | Baseline cũ |
| PhoBERT NoSeg V2, whitespace + word-boundary decoder | 36.13 | 43.81 | Baseline cũ |
| XLM-R historical subword recipe | 48.48 | 61.82 | Recipe lịch sử, khác pipeline native subword hiện hành |

Các kết quả trên đều thuộc Dev; không dùng Public Test hoặc Domain Test để tuning. XLM-R native subword là pipeline hiện hành, không được đánh đồng với baseline XLM-R whitespace cũ.

Chi tiết, giới hạn và evidence: [QA V2](qa_v2/README.md).


Phân tích lỗi hiện hành: [CSV phân tích V2](viquad_66_error.csv) (ChatGPT hỗ trợ gợi ý taxonomy/diễn giải, A rà soát và điều chỉnh; nhãn chưa được xác nhận độc lập). CSV này phục vụ error analysis, không phải Gold adjudication chính thức. Nguồn chuẩn: [QA V2](qa_v2/README.md).
