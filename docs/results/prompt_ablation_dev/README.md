# Ablation prompt có/không ràng buộc ngữ cảnh trên 30 câu dev, k = 3 (kiểm tra kỹ thuật)

Kết quả của `notebooks/09_kaggle_prompt_ablation_dev.ipynb`, chạy trên Kaggle (Tesla T4, transformers 5.20.2) với dataset dựng từ mã có mã băm ghi ở `code_snapshot` của file kết quả. Cấu hình truy hồi: hybrid (BM25 + BGE-M3, RRF), top-3, `rrf_k = 60`, không xếp hạng lại theo tiêu đề, 216 chunk; Qwen2.5-7B-Instruct 4-bit, `max_new_tokens = 256`, `max_retries = 2`, seed 0.

| File | Nội dung |
|---|---|
| `prompt_ablation_constrained_answers.jsonl`, `prompt_ablation_unconstrained_answers.jsonl` | `id`, `answer` của 30 câu dev theo từng biến thể; đầu vào của `scripts/grading_tool.py export` (mã băm ở `answers_sha256_12` trong file kết quả) |
| `prompt_ablation_dev_results.json` | môi trường, cấu hình, hai system prompt đầy đủ, mã băm mã nguồn và gold, tổng hợp theo biến thể, từng câu |
| `prompt_ablation_dev_items.csv` | từng câu của từng biến thể |

Biến thể: `constrained` là prompt v1; `unconstrained` bỏ hai câu (câu "chỉ dựa trên ngữ cảnh, không dùng kiến thức bên ngoài" và câu từ chối cố định), vẫn đưa 3 đoạn truy hồi vào lời nhắn người dùng và vẫn yêu cầu nêu nguồn `[n]`.

## Tổng hợp tự động (30 câu: 27 trong phạm vi, 3 ngoài phạm vi)

| Chỉ số | `constrained` | `unconstrained` |
|---|---|---|
| Từ chối đúng câu cố định, trong phạm vi / ngoài phạm vi | 1 (A20) / 3 | 0 / 0 |
| Câu lẫn CJK, câu phải sinh lại | 0, 0 | 0, 0 |
| Câu có trích dẫn `[n]` ngoài 1..3 | 0 | 1 |
| Câu trả lời không có `[n]` (không tính câu từ chối) | 1 | 2 |
| Độ dài trung vị (ký tự) | 77 | 87 |
| Độ trễ sinh trung vị / tối đa (giây) | 1,81 / 3,03 | 2,05 / 5,74 |
| VRAM đỉnh | 8,12 GB | 8,11 GB |

- Truy hồi giống nhau ở hai biến thể (`same_retrieval_both_variants = true`); Khoản đúng nằm ở hạng 1 hoặc 2 của top-3 ở 27/27 câu trong phạm vi.
- `constrained` trùng từng chữ với phần sinh của `scripts/run_rag_final.py` (notebook 14, chạy độc lập) ở 30/30 câu.
- Đọc tay ba câu ngoài phạm vi ở `unconstrained` (chưa phải nhãn chấm): A33 trả lời nội dung ("tầng stratosphere [12]", trích dẫn ngoài danh sách), B33 nêu ngữ cảnh không đề cập rồi tiếp tục gợi ý, C29 nêu không có thông tin chi tiết. `auto_flag = refused` chỉ nhận đúng câu cố định nên không dùng để so hai biến thể.

## Giới hạn

- Nhãn chỉ do hai người chấm (C chính, A lượt hai) trên dev. Xem phần nhãn chấm bên dưới.
- Chỉ có 3 câu ngoài phạm vi: báo dạng "x/3", không báo CI. Dev đã được dùng để thiết kế prompt.
- Truy hồi đúng ở 27/27 câu nên ablation không đo tình huống truy hồi trượt.
- `unconstrained` vẫn đưa ngữ cảnh và yêu cầu nêu nguồn; kết quả là ước lượng của việc bỏ hai câu ràng buộc, không phải so với LLM không có ngữ cảnh.
- Lần sinh đầu greedy; lần sinh lại do lẫn CJK lấy mẫu (không xảy ra trong lần chạy này).

So sánh tự động với chế độ trích xuất: `docs/results/modes_dev/`.

## Nhãn chấm (30 câu dev, k = 3)

`grading_dev_labels.csv` (`id`, `system`, `label` của C, `label_second` của A) và `grading_dev_summary.json` là kết quả chấm theo `docs/hallucination_protocol.md`: 90 mục (3 cấu hình × 30 câu) xuất bằng `scripts/grading_tool.py export --split dev`, chấm trên bảng đã ẩn tên cấu hình; ánh xạ không được chuyển cho người chấm. Đây là chấm thử trên dev, không thay cho chấm mù ba người của Tuần 5. Nhãn dùng để báo cáo là nhãn của C; A chấm lại cả 90 mục. Đáp án đối chiếu với gold và văn bản Khoản nguồn.

| Cấu hình | đúng | đúng một phần | từ chối sai | từ chối đúng | sai_bia (ảo giác) |
|---|---|---|---|---|---|
| `constrained` (sinh) | 25/27 | 1 (A05) | 1 (A20) | 3/3 | 0/30 |
| `unconstrained` (sinh) | 26/27 | 1 (A20) | 0 | 1/3 | 2/30: A33, C29 (ngoài phạm vi) |
| trích xuất | 20/27 | 1 (C06) | 2 (B12, C23) | 3/3 | 4 câu sai (không áp dụng khái niệm ảo giác): A26, B21, B23, B24 |

- Bốn câu sai của chế độ trích xuất trùng với bốn câu chọn nhầm đoạn ở `docs/results/extractive_dev/README.md`.
- Ngoài phạm vi chỉ có 3 câu, báo dạng x/3; CI do công cụ in ra cho nhóm này suy biến thành một điểm và không có ý nghĩa.
- Đồng thuận giữa C và A: 87/90 mục trùng cả 5 nhãn; Cohen's kappa 0,904 (5 nhãn) và 0,903 (nhãn nhị phân ảo giác). Ba mục lệch: B24 trích xuất (C `sai_bia`, A `dung_mot_phan`), A05 `constrained` (C `dung_mot_phan`, A `dung`), C06 trích xuất (C `dung_mot_phan`, A `dung`). Các mục thuộc cùng một câu hỏi không độc lập nên khoảng tin cậy của kappa rộng hơn con số gợi ý.
- Với 27 câu trong phạm vi, `unconstrained` không sai nội dung ở câu trong phạm vi nào; chênh lệch ảo giác giữa hai biến thể đến hoàn toàn từ hai câu ngoài phạm vi (A33, C29), nên chưa tính CI cặp.
- Kappa trong `grading_dev_summary.json` mục `agreement` tính trên 90 mục của hai người chấm đầy đủ; phần `systems` tính từ nhãn của C.
