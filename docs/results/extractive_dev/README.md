# Chế độ trích xuất trên 30 câu dev, k = 3 (kiểm tra kỹ thuật)

Kết quả của `notebooks/08_kaggle_extractive_dev_run.ipynb`, chạy trên Kaggle (Tesla T4) với checkpoint PhoBERT V2 của A (LR 5e-5, seed 12; mã băm `config.json` `5266845f…`, khớp `official_checkpoint.json` của A) và dataset dựng từ mã có mã băm ghi ở `code_snapshot` của file kết quả.

| File | Nội dung |
|---|---|
| `extractive_dev_answers.jsonl` | `id`, `answer` của 30 câu dev; câu từ chối là câu từ chối cố định |
| `extractive_dev_results.json` | môi trường, cấu hình, mã băm mã nguồn và gold, tổng hợp, từng câu (kèm `score_diff`, đoạn nguồn, độ trễ) |
| `extractive_dev_items.csv` | từng câu, mở được bằng bảng tính |

Cấu hình: truy hồi hybrid (BM25 + BGE-M3, RRF), top-3 (k do B chốt, `docs/results/rag_k_ablation/`), `rrf_k = 60`, không xếp hạng lại theo tiêu đề, 216 chunk; ngưỡng từ chối `score_diff <= 0`.

Tổng hợp (30 câu: 27 trong phạm vi, 3 ngoài phạm vi):

| Ngưỡng | EM tất cả | F1 tất cả | EM trong phạm vi | F1 trong phạm vi | Số câu trả lời |
|---|---|---|---|---|---|
| 0,0 (cấu hình chạy) | 63,33 | 79,35 | 59,26 | 77,06 | 25 |
| -1,489326 (ngưỡng tinh chỉnh trên ViQuAD Dev ở `docs/results/qa_week3_A_training_summary.md`, tính lại từ `score_diff`) | 63,33 | 77,13 | 59,26 | 74,59 | 24 |

- Khoản đúng nằm trong top-1 / top-3 truy hồi: 24 / 27 (trên 27 câu trong phạm vi).
- Đoạn PhoBERT chọn thuộc Khoản đúng: 23/27. Bốn câu còn lại (A26, B21, B23, B24) có Khoản đúng ở hạng 1 nhưng khoảng được chọn nằm ở đoạn khác.
- Cả 3 câu ngoài phạm vi bị từ chối (`score_diff` 18,66 / 7,96 / 7,73). Hai câu trong phạm vi bị từ chối: B12 (`score_diff` 0,65) và C23 (1,18); cả hai có Khoản đúng ở hạng 1.
- Độ trễ trung vị mỗi câu: truy hồi 0,021 giây, trích xuất 0,056 giây; VRAM đỉnh 2,83 GB (chưa có Qwen).
- Đáp án trùng từng chữ với phần trích xuất của `scripts/run_rag_final.py` (notebook 14) ở 30/30 câu.

Lưu ý khi dùng:

- Đây là 30 câu dev của bộ Gold chính thức (`data/gold/gold_dev.jsonl`), đã dùng để thiết kế; không đưa vào báo cáo như kết quả đánh giá cuối.
- Ngưỡng 0 không được chọn trên 30 câu này. Ngưỡng -1,489326 được tinh chỉnh trên ViQuAD Dev cho một checkpoint huấn luyện trước đó; ngưỡng tinh chỉnh của V2 là 0,248 (`docs/results/qa_v2/README.md`) và chưa được thử trên miền Quy chế. Dòng thứ hai của bảng chỉ để tham khảo.
- Bốn câu chọn nhầm đoạn chưa phân biệt được giữa điểm logit chưa hiệu chỉnh giữa các đoạn và lỗi đọc trong đoạn.
- `config.checkpoint` đã thay tên tài khoản Kaggle bằng `<kaggle-user>`.
