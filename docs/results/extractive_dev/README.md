# Chế độ trích xuất trên 30 câu dev, k = 3 (kiểm tra kỹ thuật)

Kết quả của `notebooks/08_kaggle_extractive_dev_run.ipynb`, chạy trên Kaggle (Tesla T4) với checkpoint PhoBERT V2 chính thức của A (LR 5e-5, seed 12) và Dataset `vi-qa-rag-k3-v2`.

| File | Nội dung |
|---|---|
| `extractive_dev_answers.jsonl` | `id`, `answer` của 30 câu dev; câu từ chối là câu từ chối cố định |
| `extractive_dev_results.json` | môi trường, cấu hình, mã băm mã nguồn và gold, tổng hợp, từng câu (kèm `score_diff`, đoạn nguồn, độ trễ) |
| `extractive_dev_items.csv` | từng câu, mở được bằng bảng tính |

Cấu hình: truy hồi hybrid (BM25 + BGE-M3, RRF), top-3 (k do B chốt, `docs/results/rag_k_ablation/`), `rrf_k = 60`, không xếp hạng lại theo tiêu đề, 216 chunk; trả lời khi `score_diff <= 0`, từ chối khi `score_diff > 0` (`score_diff` = điểm null nhỏ nhất trừ điểm khoảng tốt nhất).

Tổng hợp (30 câu: 27 trong phạm vi, 3 ngoài phạm vi):

| Ngưỡng | EM tất cả | F1 tất cả | EM trong phạm vi | F1 trong phạm vi | Số câu trả lời |
|---|---|---|---|---|---|
| 0,0 (cấu hình chạy) | 63,33 | 79,35 | 59,26 | 77,06 | 25 |
| 0,2480 (ngưỡng V2 tinh chỉnh trên ViQuAD Dev, tính lại từ `score_diff`) | 63,33 | 79,35 | 59,26 | 77,06 | 25 |

- Khoản đúng nằm trong top-1 / top-3 truy hồi: 24 / 27 (trên 27 câu trong phạm vi).
- Số top-1 ở đây (24) thấp hơn lần chạy top-5 (25, `docs/results/rag_v1_dev/`) vì `hybrid_retrieve` lấy đúng `top_k` ứng viên từ mỗi nhánh trước khi hợp nhất RRF, nên đổi k có thể đổi cả hạng 1; trên 30 câu dev chỉ C25 khác (hạng 1 ở k = 5, hạng 2 ở k = 3).
- Đoạn PhoBERT chọn thuộc Khoản đúng: 23/27. Bốn câu còn lại (A26, B21, B23, B24) có Khoản đúng ở hạng 1 nhưng khoảng được chọn nằm ở đoạn khác.
- Cả 3 câu ngoài phạm vi bị từ chối (`score_diff` 18,66 / 7,96 / 7,73). Hai câu trong phạm vi bị từ chối: B12 (0,65) và C23 (1,18); cả hai có Khoản đúng ở hạng 1.
- Độ trễ trung vị mỗi câu: truy hồi 0,021 giây, trích xuất 0,056 giây; VRAM đỉnh 2,83 GB (chưa có Qwen).
- Đáp án trùng từng chữ với phần trích xuất của `scripts/run_rag_final.py` (notebook 14) ở 30/30 câu.

Lưu ý khi dùng:

- Đây là 30 câu dev của bộ Gold chính thức (`data/gold/gold_dev.jsonl`), đã dùng để thiết kế; không đưa vào báo cáo như kết quả đánh giá cuối.
- Ngưỡng 0 không được chọn trên 30 câu này.
- Mục `summary.scores.viquad_tuned` trong file kết quả dùng ngưỡng -1,489326 của một checkpoint huấn luyện trước đó (EM/F1 tất cả 63,33 / 77,13), không phải ngưỡng của V2.
- B1 của V2 trên 30 câu dev (BM25 top-3, ngưỡng 0, W&B `1ooq4uiu`) đạt EM/F1 63,33 / 78,98. Hai bên khác cấu hình truy hồi; 30 câu chưa đủ để kết luận cấu hình nào tốt hơn.
- Bốn câu chọn nhầm đoạn chưa phân biệt được giữa điểm logit chưa hiệu chỉnh giữa các đoạn và lỗi đọc trong đoạn.

## Nguồn gốc

- Checkpoint: file kết quả không ghi `checkpoint_sha256`. Đối chiếu sau lần chạy (3/12/2026): cả 10 file trong `best_model` của `vi-qa-rag-k3-v2.zip` trùng SHA-256 với V2 chính thức (`model.safetensors` `91da676e6e34…`, `qa_head.pt` `9d322cc56b09…`).
- Mã nguồn, gold, PDF: mọi mã băm trong `code_snapshot` và `gold_dev_sha256_12` trùng file trong zip đó (xuống dòng CRLF); PDF trong zip có SHA-256 `6c23e1f02f20…`.
- Dataset được dựng từ mã mới hơn nhánh `rag/extractive-mode`: `src/extractive.py` giống hệt; `src/pipeline.py` khác giá trị mặc định `top_k` và tham số `prompt` của chế độ sinh; `src/generate.py` và `app/app.py` cũng khác. Notebook 08 truyền `top_k = 3` tường minh.
- `config.checkpoint` đã thay tên tài khoản Kaggle bằng `<kaggle-user>`.
- Notebook 08 hiện hành chỉ ghi hai thành phần cuối của đường dẫn checkpoint, kiểm mã băm mã nguồn, gold và PDF với commit `323599d` trước khi chạy, và ghi thêm `checkpoint_sha256`, `code_snapshot_lf`, `pdf_sha256`; file kết quả này được tạo trước đó nên không có các khóa này.
- Bản trước (top-5, checkpoint huấn luyện lịch sử `i0pttl2l`, EM/F1 66,67 / 82,09) còn trong lịch sử git (`b03cff7`) và W&B `mgxsntmn`; không dùng.
