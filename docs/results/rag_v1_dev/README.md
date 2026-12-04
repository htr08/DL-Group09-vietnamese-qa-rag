# RAG v1 trên 30 câu dev, k = 3 (kiểm tra kỹ thuật)

Kết quả RAG v1 (prompt v1, hybrid BM25 + BGE-M3 với RRF, Qwen2.5-7B-Instruct 4-bit) trên 30 câu dev, với k = 3 là giá trị B chốt sau ablation k ∈ {3, 5, 10} (`docs/results/rag_k_ablation/`). Số liệu lấy từ biến thể `constrained` của `notebooks/09_kaggle_prompt_ablation_dev.ipynb` (Kaggle, Tesla T4, dataset dựng từ mã có mã băm ghi ở `code_snapshot` của file kết quả); biến thể này chính là prompt v1 nên không chạy lại notebook 07.

| File | Nội dung |
|---|---|
| `rag_v1_dev_answers.jsonl` | `id`, `answer` của 30 câu dev; trùng `prompt_ablation_constrained_answers.jsonl`; đầu vào của `scripts/grading_tool.py export` |
| `rag_v1_dev_results.json` | môi trường, cấu hình, mã băm mã nguồn và gold, độ trễ, VRAM, từng câu; trường `derived_from` ghi nguồn |
| `rag_v1_dev_items.csv` | từng câu, mở được bằng bảng tính |

Ba file được trích từ `docs/results/prompt_ablation_dev/` (biến thể `constrained`); `gold_in_top_k` và `median_retrieval_seconds` được tính lại từ `first_gold_rank` và `retrieval_seconds` của từng câu.

Tổng hợp (30 câu: 27 trong phạm vi, 3 ngoài phạm vi):

| Chỉ số | Giá trị |
|---|---|
| Khoản đúng nằm trong top-1 / top-3 truy hồi (27 câu trong phạm vi) | 24 / 27 |
| Câu trong phạm vi bị từ chối | 1 (A20) |
| Câu ngoài phạm vi bị từ chối | 3/3 |
| Câu lẫn ký tự CJK, câu phải sinh lại, câu trích dẫn ngoài 1..3 | 0, 0, 0 |
| Độ trễ trung vị: truy hồi / sinh (tối đa khi sinh) | 0,022 s / 1,81 s (3,03 s) |
| VRAM đỉnh (Qwen 4-bit cùng BGE-M3 trên GPU) | 8,12 GB |

Lưu ý khi dùng:

- Cấu hình: `top_k = 3`, `rrf_k = 60`, không xếp hạng lại theo tiêu đề, 216 chunk, `max_new_tokens = 256`, `max_retries = 2`, seed 0.
- Đây là dữ liệu để thử giao thức chấm ảo giác trên dev, chưa có nhãn chấm; không dùng làm kết quả đánh giá cuối trong báo cáo. Các câu dev đã được dùng để thiết kế.
- Số câu trích dẫn ngoài 1..3 bằng 0 chỉ nghĩa là không có số nguồn `[n]` vượt quá số đoạn đưa vào (`find_invalid_citations`); chưa kiểm đoạn được trích có hỗ trợ câu trả lời hay không.
- `auto_flag = refused` chỉ nghĩa là câu trả lời đúng bằng câu từ chối cố định; nhãn đúng/sai/ảo giác do người chấm gán.
- Giới hạn của ablation prompt (truy hồi đúng ở 27/27 câu, chỉ 3 câu ngoài phạm vi) xem `docs/results/prompt_ablation_dev/README.md`.
