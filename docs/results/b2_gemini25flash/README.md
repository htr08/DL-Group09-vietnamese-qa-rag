# B2 — hệ thống nền (Gemini 2.5 Flash, cắt đoạn gốc) trên 100 câu Gold

> Trạng thái: đã chạy đủ 100/100 câu (30 dev, 70 test), không còn dòng lỗi. **Chưa chấm**: chờ chốt nhãn Gold rồi chấm bằng giao thức chung.

- Mô hình sinh: `gemini-2.5-flash` (`gemini-3.8-flash` và `gemini-3.5-flash-lite` trả 503 liên tục nên không dùng được).
- Cấu hình: cắt đoạn gốc 300, top_k=5, rrf_k=15, temperature=0.2, một lượt sinh mỗi câu, không tự nối tiếp.
- Chạy bằng `scripts/run_b2.py`, từ 26/11 đến 1/12/2026, chia nhiều đợt vì hạn mức free-tier khoảng 20 lượt sinh/ngày. Script dừng ở lỗi đầu tiên và bỏ dòng lỗi khi chạy lại.
- `answers.jsonl`: đáp án và ngữ cảnh truy hồi của từng câu. `calls.jsonl`: nhật ký từng lệnh gọi API (gồm các lần 429/503 bị dừng).
- Gold dev/test dùng khi chạy trùng với `data/gold/` trên main tại thời điểm chạy.
