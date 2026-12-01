# So sánh chế độ sinh và chế độ trích xuất trên 30 câu dev, k = 3 (tự động)

Tạo bởi `scripts/compare_modes_dev.py` từ `docs/results/prompt_ablation_dev/prompt_ablation_dev_results.json` (biến thể `constrained`) và `docs/results/extractive_dev/extractive_dev_results.json`. Hai bên dùng cùng 216 chunk, top-3, `rrf_k = 60` và cùng danh sách đoạn truy hồi ở 30/30 câu (script kiểm tra).

| Chỉ số (27 câu trong phạm vi, 3 ngoài phạm vi) | Sinh (Qwen2.5-7B) | Trích xuất (PhoBERT V2, LR 5e-5, seed 12) |
|---|---|---|
| Từ chối trong phạm vi | 1 | 2 (không trùng câu) |
| Từ chối ngoài phạm vi | 3/3 | 3/3 |
| F1 token trong phạm vi (chỉ tham khảo) | 59,08 | 77,06 |
| EM trong phạm vi | không áp dụng | 59,26 |
| Câu trả lời chứa đáp án gold (so chuỗi chuẩn hóa) | 26/27 | không áp dụng |
| Độ dài trung vị (ký tự) | 77 | 25 |
| Độ trễ trung vị mỗi câu: truy hồi + sinh/trích xuất | 1,83 giây | 0,08 giây |
| Độ trễ tối đa | 3,05 giây | 0,17 giây |

Giới hạn:
- F1 token của câu sinh bị kéo thấp vì câu dài hơn span gold (kế hoạch mục 3.4); không dùng làm chỉ số chính. Tỷ lệ ảo giác, đúng và từ chối đúng/sai xem `docs/results/prompt_ablation_dev/README.md` (phần nhãn chấm).
- Độ trễ đo ở hai phiên Kaggle khác nhau: sinh (Qwen và BGE-M3 cùng GPU, VRAM đỉnh 8,12 GB) và trích xuất (không có Qwen, VRAM đỉnh 2,83 GB).
- Chế độ trích xuất dùng ngưỡng từ chối 0 và checkpoint V2 của A chưa được chốt là bản cuối; 30 câu dev đã dùng để thiết kế.
