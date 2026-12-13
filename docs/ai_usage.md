# Khai báo sử dụng công cụ AI

Đề bài cho phép dùng công cụ AI với điều kiện khai báo trong báo cáo mục đích sử dụng; phần vấn đáp có thể hỏi cả đoạn code do AI viết. File này là nguồn cho phần khai báo trong báo cáo cuối.

## 1. Phạm vi sử dụng AI của Nguyễn Thị Hiền Trang (RAG & Product Lead)

Phạm vi công việc của C theo `docs/project_plan.md` (mục 2): repo, CI, W&B, Charter; thay Gemini bằng Qwen2.5-7B-Instruct (4-bit); prompt, ràng buộc ngữ cảnh và hành vi từ chối; chạy baseline B2; giao thức chấm ảo giác (chấm mù); demo chatbot; hợp nhất báo cáo ACL và slide. Hạng mục LoRA được quyết định no-go nên phần việc của C không có vòng lặp huấn luyện. Công cụ AI sử dụng: Claude Code. Việc sử dụng được chia thành năm mức như sau.

### 1.1. Tự thực hiện; AI chỉ dùng để giải thích khái niệm, không sinh mã

- **Hàm bootstrap** (`src/metrics.py`): bootstrap CI và bootstrap ghép cặp cho chênh lệch giữa hai cấu hình.
- **Hàm chấm mù và đồng thuận** (`src/grading.py`, `src/gold.py`): chia câu hỏi cho người chấm, tạo bảng chấm ẩn tên hệ thống, gộp nhãn, phân xử bất đồng, Cohen's kappa; so khớp nhãn của tác giả và người gán nhãn, tỉ lệ đồng thuận theo đoạn nguồn và theo đáp án.
- **Phần tự cài của thành viên khác** (EM/F1, sliding window và ánh xạ offset của A; Recall@k, MRR@k và RRF của B): khi review PR, AI chỉ được dùng để giải thích mã và công thức.
- **Kiểm chứng:** unit test trong `tests/test_metrics.py`, `tests/test_grading.py`, `tests/test_gold.py`; kết quả đối chiếu thủ công trên một vài ví dụ nhỏ.

### 1.2. Tự thực hiện; không dùng AI

- **Tập 100 câu miền Quy chế:** viết 34 câu hỏi (gồm các câu ngoài phạm vi) kèm đoạn nguồn (mã Điều, Khoản) và đáp án; gán nhãn độc lập 33 câu của A mà không xem nhãn của tác giả; chủ trì thống nhất bất đồng.
- **Bộ câu hỏi Samsung S24:** kiểm tra nhãn các câu do B viết (`docs/results/samsung_label_check/`).
- **Chấm ảo giác trên 70 câu test:** chấm mù phần câu hỏi được phân công cho mọi cấu hình; chấm lại 30% phần của A để tính kappa.
- Công cụ AI không được dùng để đề xuất câu hỏi, đáp án, đoạn nguồn hay nhãn chấm, vì các nhãn này là gold của tập đánh giá.

### 1.3. Tự thực hiện; AI hỗ trợ tổng hợp số liệu

- **Thiết kế thí nghiệm:** chọn các ablation phía RAG (có/không ràng buộc ngữ cảnh, chế độ sinh so với chế độ trích xuất, số đoạn k) và chọn cấu hình cuối trước experiment freeze.
- **Phân tích lỗi:** gán loại lỗi RAG (Đúng / Đúng một phần / Sai-bịa / Từ chối đúng / Từ chối sai) cho từng câu trả lời, xác định nguyên nhân lỗi (truy hồi sai đoạn, mô hình bỏ qua ngữ cảnh, từ chối khi ngữ cảnh đã đủ…) và rút kết luận.
- **Phạm vi của AI:** đếm và tổng hợp nhãn đã gán thành bảng, gợi ý cách trình bày bảng và hình; các nhận định về nguyên nhân và kết luận không lấy từ AI.

### 1.4. AI viết bản nháp; C đọc, chỉnh sửa và kiểm tra lại

- **Mã nguồn:** pipeline RAG và phần sinh (`src/pipeline.py`, `src/generate.py`: prompt có ràng buộc ngữ cảnh, phát hiện từ chối, kiểm tra ký tự CJK và trích dẫn không hợp lệ, nạp Qwen2.5-7B 4-bit); script chạy B2 và cấu hình cuối (`scripts/run_b2.py`, `scripts/run_rag_final.py`); công cụ xuất và gộp bảng chấm (`scripts/grading_tool.py`, `scripts/gold_tool.py`); script so sánh và chấm điểm (`scripts/compare_modes_dev.py`, `scripts/score_answers.py`, `docs/results/samsung_label_check/compare.py`); demo Gradio (`app/app.py`); notebook chạy trên Kaggle.
- **Tài liệu:** README, docstring, giao thức chấm ảo giác và hướng dẫn gán nhãn (`docs/hallucination_protocol.md`, `docs/annotation_guide.md`), Charter, mô tả PR.
- **Báo cáo và slide:** khung LaTeX của Milestone và báo cáo cuối; bản nháp văn bản các phần do C phụ trách (phương pháp và kết quả RAG, phân tích, Related Work về RAG và ảo giác, Limitations, khai báo công cụ AI); hợp nhất văn phong giữa các phần của ba thành viên; bản nháp slide.
- **Kiểm chứng:** mã được đọc từng đoạn, chỉnh sửa, chạy unit test và chạy thật trên Kaggle trước khi merge. Số liệu trong báo cáo lấy trực tiếp từ các file kết quả trong `docs/results/`; nhận định trong văn bản phải khớp với phân tích ở mục 1.3; trích dẫn chỉ gồm tài liệu đã đọc và ghi trong `docs/reading_notes.md`.

### 1.5. Giao cho AI; C kiểm tra kết quả

- Boilerplate: `.gitignore`, workflow GitHub Actions (`.github/workflows/ci.yml`), khung unit test.
- Đọc và xử lý lỗi cài đặt, lỗi môi trường (Kaggle, Qdrant, thư viện Python).
- Chuyển log và file kết quả thành bảng LaTeX.
- Kiểm tra định dạng ACL, giới hạn trang và chính tả.
- Review PR để phát hiện lỗi; giải thích đoạn mã lạ, kể cả mã của hệ thống nền.
- **Kiểm chứng:** CI phải chạy qua; bảng LaTeX được đối chiếu với file kết quả gốc; nhận xét review được C đọc và xác nhận trước khi đăng lên PR.

## Phạm vi sử dụng AI của Nguyễn Hữu Hoà (Extractive QA Engineer)

Phạm vi công việc của A theo `docs/project_plan.md`: xử lý dữ liệu ViQuAD 2.0, triển khai đọc hiểu trích xuất, huấn luyện và đánh giá PhoBERT, XLM-R, thực hiện ablation và phân tích lỗi. Công cụ AI sử dụng: ChatGPT.

### 1. Tham khảo kiến thức và giải pháp kỹ thuật

- Tìm hiểu cơ chế tách từ, sliding window, ánh xạ offset và xử lý câu hỏi không có đáp án.
- Tham khảo phương pháp fine-tuning, lựa chọn siêu tham số và đánh giá mô hình.

### 2. Thực hiện và kiểm chứng thực nghiệm

- Thiết lập môi trường huấn luyện trên Kaggle.
- Chạy các cấu hình thực nghiệm, theo dõi quá trình huấn luyện và quản lý checkpoint.
- Kiểm tra kết quả thông qua log W&B và dữ liệu đầu ra.

### 3. AI hỗ trợ phân tích và tổng hợp

- Hỗ trợ tổng hợp chỉ số đánh giá và trình bày kết quả thực nghiệm.
- Tham khảo cách phân loại lỗi, rà soát ngữ nghĩa và đề xuất điều chỉnh nhãn.
- Đối chiếu kết quả thông qua dữ liệu thực tế và thảo luận trong nhóm.

### 4. AI hỗ trợ triển khai

- Tham khảo phương án triển khai, hỗ trợ viết và điều chỉnh mã nguồn.
- Hỗ trợ xây dựng các script phục vụ đánh giá và kiểm tra kết quả.
- Tham khảo cách tổ chức tài liệu và trình bày báo cáo.

### 5. AI hỗ trợ kiểm tra kỹ thuật

- Rà soát mã nguồn, kiểm tra tính nhất quán của số liệu và hỗ trợ xử lý phản hồi review.

## Phạm vi sử dụng AI của Nguyễn Bá Hiển (Retrieval Engineer)

| Ngày | Người dùng | Công cụ | Mục đích | Phần bị ảnh hưởng | Cách kiểm chứng |
|---|---|---|---|---|---|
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

- Đoạn code do AI viết đều được thành viên phụ trách đọc, hiểu và chịu trách nhiệm giải thích khi vấn đáp.
- Mỗi lần gọi API Gemini cho B2 được ghi lại cùng cấu hình (mô hình, `RRF_K`, ngày chạy).
