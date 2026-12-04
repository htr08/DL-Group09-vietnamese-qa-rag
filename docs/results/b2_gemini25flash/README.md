# B2 — hệ thống nền (Gemini 2.5 Flash, cắt đoạn gốc) trên 100 câu Gold

> Trạng thái: đã chạy đủ 100/100 câu (30 dev, 70 test), không còn dòng lỗi. Test (70 câu): đã chấm mù cùng bốn cấu hình khác theo `docs/hallucination_protocol.md`, kết quả ở `docs/results/test_week5/` (Bảng 3). Dev (30 câu): chưa chấm.

- Mô hình sinh: `gemini-2.5-flash`; cả 100 dòng trong `answers.jsonl` có `config.chat_model` giống nhau.
- Cấu hình: cắt đoạn gốc 300, top_k=5, rrf_k=15, temperature=0.2, một lượt sinh mỗi câu, không tự nối tiếp.
- Prompt giữ nguyên bản gốc của hệ thống nền (`legacy/rag/prompts.py`): system prompt viết cho chuyên viên content marketing; user prompt cho phép dùng kiến thức chung khi ngữ cảnh không liên quan. Đây là một yếu tố khác biệt so với hệ mới, ảnh hưởng trực tiếp đến ảo giác và từ chối.
- Chạy bằng `scripts/run_b2.py`, từ 26/11 đến 1/12/2026, chia nhiều đợt vì hạn mức free-tier khoảng 20 lượt sinh/ngày. Script dừng ở lỗi đầu tiên và bỏ dòng lỗi khi chạy lại.
- `answers.jsonl`: đáp án và ngữ cảnh truy hồi của từng câu. `calls.jsonl`: nhật ký từng lệnh gọi API (gồm các lần 404/429/503 bị dừng).

## Nhật ký lệnh gọi (`calls.jsonl`)

107 lệnh gọi sinh: 100 thành công (200) và 7 lỗi, mỗi câu lỗi sau đó được chạy lại thành công.

| Mã | Số lần | Câu (thời điểm) |
|---|---|---|
| 429 hết hạn mức | 3 | A24 (26/11), B09 (27/11), C16 (30/11) |
| 503 quá tải | 2 | A03 (26/11), C28 (1/12) |
| 404 | 2 | A03 (26/11 15:47), A24 (27/11 20:07) |

- Lỗi 404 có nội dung "models/gemini-2.5-flash is no longer available to new users" (gợi ý chuyển sang `gemini-3.8-flash`). Cùng model này sau đó trả 200 cho A03 và A24, và cả 100 câu có `chat_model = gemini-2.5-flash`. Nguyên nhân 404 rồi thành công trở lại chưa xác định; log của lần chạy này không ghi model của từng request.
- Ghi chú của người chạy cho rằng `gemini-3.8-flash` và `gemini-3.5-flash-lite` trả 503 liên tục khi thử. Nhận định này không kiểm chứng được từ `calls.jsonl`: file chỉ có 2 dòng 503 và không có trường model. Từ phiên bản hiện tại, runner ghi thêm `model` vào mỗi dòng.

## Truy xuất nguồn gốc

Các lần chạy cho kết quả này dùng phiên bản runner cũ, chưa ghi manifest. Những gì xác định lại được tại thời điểm viết (1/12/2026):

- Gold: `data/gold/gold_dev.jsonl` và `gold_test.jsonl` trên main không đổi từ commit `2d1b1b3` (23/11), trước lần chạy đầu (26/11). Cả 100 `id`, `question`, `split` trong `answers.jsonl` khớp với hai file này. SHA-256: dev `2abab76b57a4c27ea4b0841f15ae1c4fc68b30aa7ee032fd5a7c2a8997b17dbe`, test `43a0aa1b8ee585d8c9cd7e35cc8a876adea6d37f04377b7d4ed56315fdea693a`.
- PDF: `data/domain/dhqghn_quy_che_dao_tao_dai_hoc_2014.pdf`, SHA-256 `6c23e1f02f206a4b9c71c42bcfd2b4846852e991d1bcd419c6db6ef396cf5a39`.
- Mã gốc của hệ thống nền: commit cố định `718631f371be011bb7d96f1bd27214f368dfa12e` (docs/reuse_vs_new.md); bản sao `legacy/` ở commit `ec633c1` có mã băm blob trùng với bản này.
- Chưa ghi lại được cho lần chạy này: hash của prompt, dòng lệnh từng đợt, phiên bản runner đã dùng ở từng đợt, phiên bản các thư viện (`langchain-google-genai`, `google-genai`, ...) và model của đệm embedding (đệm cũ chỉ lưu văn bản và vector).
- Ngân sách: `generate_calls_today` đạt 22 (câu A23), lớn hơn mặc định hiện tại `--gen-budget 18`. Các đợt trước đó vì vậy đã chạy với `--gen-budget` lớn hơn mặc định (hoặc runner cũ có mặc định khác); giá trị thực tế không được lưu.

Từ runner hiện tại, mỗi lần chạy tạo `<kết_quả>.manifest.json` (model, embedding, cấu hình, SHA-256 của PDF, gold, prompt và script, commit và mã băm của mã gốc đã đối chiếu, dòng lệnh, `--gen-budget`). Manifest ghi thêm phiên bản các thư viện đã cài (`libraries`, `python`). Manifest và đệm embedding được kiểm trước khi nạp tài liệu, nên cấu hình không khớp không tiêu tốn lượt embedding; chạy tiếp với manifest không khớp bị dừng (mã thoát 5). Đệm embedding gắn với model embedding (khác model thì dừng, mã thoát 6). Ngân sách lượt sinh, ngân sách embedding theo ngày (`--embed-budget`, mặc định 950) và bộ giới hạn embedding theo phút (mặc định 80, hạn mức 100) dùng chung giữa các tiến trình qua tệp cạnh `--budget-file`, ngân sách tính theo (model, ngày hạn mức). Runner dừng (mã thoát 9) nếu `--base-dir/legacy` khác mã gốc ở commit cố định. Các điểm này được bổ sung sau khi đã chạy xong, không áp dụng cho `answers.jsonl` hiện có. Phiên bản thư viện không được ghim trong script; nên ghim bằng requirements của venv chạy B2, manifest sẽ xác nhận phiên bản thực tế.

- Chạy tiếp kiểm tệp kết quả cũ trước khi gọi API: JSON hỏng, id trùng hoặc ngoài gold, `question` khác gold, `answer` rỗng, `config` khác lần chạy hiện tại thì dừng (mã thoát 7). Khi chạy đủ 100 câu, runner kiểm lại cả tệp (id duy nhất, không rỗng, cùng cấu hình, đủ số câu; mã thoát 8). `answers.jsonl` hiện có qua cả hai kiểm tra (100 id duy nhất, một `config`).
