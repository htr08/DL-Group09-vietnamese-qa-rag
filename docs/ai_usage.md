# Khai báo sử dụng công cụ AI

Đề bài cho phép dùng công cụ AI với điều kiện khai báo trong báo cáo mục đích sử dụng; phần vấn đáp có thể hỏi cả đoạn code do AI viết. File này là nguồn cho phần khai báo trong báo cáo cuối. Mỗi lần sử dụng được ghi tại thời điểm thực hiện.

## 1. Công cụ AI hỗ trợ phát triển

| Ngày | Người dùng | Công cụ | Mục đích | Phần bị ảnh hưởng | Cách kiểm chứng |
|---|---|---|---|---|---|
| 2026-11-11 | C | Claude Code | Rà soát kế hoạch dự án so với đề bài; chỉnh nội dung kế hoạch | `docs/project_plan.md`, `docs/ai_usage.md` | Người dùng đọc lại và đối chiếu với đề bài và `docs/charter.md` |
| 2026-11-19 | B | Antigravity (Gemini) | Hỗ trợ tách và viết module truy hồi (BM25, BGE-M3 Dense, RRF, rerank tiêu đề), cắt đoạn Quy chế theo Điều–Khoản–Điểm và pipeline đánh giá | `src/retrieval.py`, `scripts/build_index.py`, `scripts/run_eval.py`, `tests/test_retrieval.py`, `tests/test_run_eval.py` | Chạy `pytest` kiểm tra công thức RRF/rerank/splitting; đọc code và đối chiếu kết quả trên tập Dev (PR #11, #23) |
| 2026-11-30 | B | Antigravity (Gemini) | Hỗ trợ chuẩn hóa tập lệch ngôn ngữ Samsung S24, thêm phân tầng thuật ngữ Latinh và random baseline trong script đánh giá | `data/domain/samsung_s24_queries.jsonl`, `scripts/run_eval.py`, `docs/results/retrieval_samsung.json` | Rà soát nhãn 27 câu hỏi, chạy `pytest tests/test_run_eval.py` và kiểm tra đầu ra JSON/Markdown (PR #27) |
| 2026-12-01 | B | Antigravity (Gemini) | Hỗ trợ viết script chạy ablation số đoạn ngữ cảnh `k ∈ {3, 5, 10}` và xuất bảng chấm mù trên `domain_dev` | `scripts/eval_rag_ablation.py`, `docs/results/rag_k_ablation/` | Đọc lại script, chạy trực tiếp trên Kaggle T4 và chấm mù thủ công đối chiếu kết quả (PR #34) |
| 2026-12-07 | B | Antigravity (Gemini) | Hỗ trợ mở rộng đánh giá Test (`viquad_test`, `domain_test` kèm `per_query`), trích xuất/phân loại 30 câu trượt ViQuAD Dev, vẽ biểu đồ Recall@k và hoàn thiện bản nháp các mục Vai trò B trong báo cáo ACL | `scripts/build_index.py`, `scripts/run_eval.py`, `scripts/analyze_retrieval_errors.py`, `scripts/plot_retrieval_recall.py`, `docs/results/retrieval_*_test.json`, `docs/results/retrieval_error_analysis_week4_5.md`, `report/final/sections/00_abstract.tex`–`05_analysis.tex`, `report/final/main.tex`, `README.md`, `docs/reading_notes.md` | Chạy toàn bộ `pytest` (`393 passed, 2 skipped`), đối chiếu từng số liệu với JSON và log W&B (`6gjjwa18`, `x29cp80g`), rà soát trực tiếp từng câu chữ và hoàn tất review PR #40–#43, #45 |

## 2. API và mô hình dùng trong hệ thống

| Thành phần | Mô hình / dịch vụ | Phạm vi sử dụng |
|---|---|---|
| Baseline B2 | Gemini (embedding và Gemini 2.5 Flash) qua API | Chỉ để chạy hệ thống nền trên tập 100 câu; không dùng trong hệ thống chính |
| Hệ thống chính | BGE-M3, Qwen2.5-7B-Instruct, PhoBERT, XLM-R (mã nguồn mở) | Chạy cục bộ hoặc trên Kaggle/Colab |

## 3. Quy ước ghi

- Mỗi dòng ở mục 1 ghi: ngày, thành viên, công cụ, việc được giao cho công cụ, file hoặc module bị ảnh hưởng, cách người dùng kiểm chứng kết quả.
- Đoạn code do AI viết đều được thành viên phụ trách đọc, hiểu và chịu trách nhiệm giải thích khi vấn đáp.
- Mỗi lần gọi API Gemini cho B2 được ghi lại cùng cấu hình (mô hình, `RRF_K`, ngày chạy).
