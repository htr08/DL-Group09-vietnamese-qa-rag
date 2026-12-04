# Kết quả test miền ứng dụng (Tuần 5, T2–T3)

70 câu test (63 trong phạm vi, 7 ngoài phạm vi). Bốn cấu hình chạy một lần ngày 3/12/2026 bằng `notebooks/16_kaggle_test_run_week5.ipynb` (commit `7378688`, Tesla T4, W&B run `qqbpqz91`; file đáp án được tải lên sau khi thu đủ phiếu, run `iyzlcrmf`, artifact `rag_final_test_answers:v0`); B2 lấy từ `docs/results/b2_gemini25flash/`. Cấu hình: `docs/test_run_week5.md`, mục 1.

| File | Nội dung |
|---|---|
| `rag_final_test_*_answers.jsonl` | đáp án của `generation` (RAG cuối), `basic`, `extractive`, `b1` |
| `rag_final_test_results.json` | cấu hình, mã băm, môi trường, từng câu, độ trễ |
| `grading/` | ba phiếu đã điền và khóa ánh xạ (commit sau khi thu đủ phiếu, để tái lập `grading_test.json`) |
| `grading_test.json` | kết quả theo nhãn chấm mù: tỷ lệ theo cấu hình, bootstrap CI 95%, kappa, mục bất đồng |
| `grading/adjudication.csv` | nhãn hiệu chỉnh sau khi mở khóa, kèm lý do |
| `grading_test_adjudicated.json` | tỷ lệ theo cấu hình sau hiệu chỉnh; kappa và bất đồng vẫn theo nhãn chấm mù |
| `auto_metrics.json` | EM/F1, số câu từ chối cố định, số câu lẫn CJK |

Phiên bản mô hình: lần chạy ngày 3/12 không ghim revision Hugging Face. Kiểm ngày 4/12/2026, nhánh `main` của `Qwen/Qwen2.5-7B-Instruct` không có commit mới từ 12/1/2025 (`a09a354`) và của `BAAI/bge-m3` từ 3/7/2024 (`5617a9f`), suy ra lần chạy đã tải hai revision này. Revision Qwen được ghim trong `src/generate.py` từ sau lần chạy; BGE-M3 chưa ghim.

## Bảng 3

| Cấu hình | EM | F1 | Đúng | Đúng một phần | Ảo giác | Từ chối đúng | Từ chối sai | Lẫn CJK | `[n]` ngoài danh sách | Độ trễ trung vị |
|---|---|---|---|---|---|---|---|---|---|---|
| B1: BM25 + PhoBERT | 57,14 | 67,38 | 65,1% | 3,2% | không áp dụng (8 câu sai) | 7/7 | 19,0% | không áp dụng | không áp dụng | 0,05 s |
| B2: hệ thống nền | 0,00 | 24,02 | 58,7% | 11,1% | 12,9% [5,7; 20,0] | 5/7 | 19,0% | 0 | không áp dụng | 4,96 s (gọi API) |
| Qwen2.5-7B, prompt cơ bản | 14,29 | 56,44 | 87,3% | 4,8% | 7,1% [1,4; 14,3] | 6/7 | 1,6% | 0 | 2 câu (A08, B07) | 2,29 s |
| Qwen2.5-7B, prompt ràng buộc (cuối) | 20,63 | 59,73 | 92,1% | 1,6% | 4,3% [0,0; 10,0] | 7/7 | 1,6% | 0 | 1 câu (A08) | 2,11 s |
| Chế độ trích xuất | 60,32 | 72,45 | 68,3% | 1,6% | không áp dụng (11 câu sai) | 7/7 | 12,7% | không áp dụng | không áp dụng | 0,08 s |

EM, F1, đúng, đúng một phần và từ chối sai tính trên 63 câu trong phạm vi; ảo giác tính trên 70 câu. EM/F1 của câu sinh bằng LLM chỉ để tham khảo. VRAM đỉnh 8,17 GB, đo chung cho bốn cấu hình chạy trên T4.

Cột `[n]` ngoài danh sách đếm tự động số câu trích số đoạn không có trong ngữ cảnh (`n_invalid_citation_answers`); cấu hình trích xuất không sinh trích dẫn và câu trả lời của B2 không dùng dạng `[n]`. Theo quy tắc 8 của giao thức, lỗi này không vào nhãn chấm tay: cả ba câu trên được chấm `dung`.

## Hiệu chỉnh nhãn sau khi mở khóa (4/12/2026)

Phiếu trong `grading/` và `grading_test.json` giữ nguyên kết quả chấm mù. Sau khi mở khóa, một lượt rà soát và góp ý ở PR #38 dẫn đến ba hiệu chỉnh, ghi trong `grading/adjudication.csv`. Các bảng trong file này dùng nhãn sau hiệu chỉnh.

| Chỉ số | Chấm mù | Sau hiệu chỉnh |
|---|---|---|
| RAG cuối: đúng / ảo giác | 93,7% / 2,9% | 92,1% / 4,3% |
| B2: ảo giác / từ chối sai | 11,4% / 20,6% | 12,9% / 19,0% |
| B1: số câu sai | 7 | 8 |
| RAG cuối − B2, ảo giác | −8,6 [−17,1; 0,0] | −8,6 [−18,6; 0,0] |
| RAG cuối − prompt cơ bản, đúng | +6,3 [+1,6; +12,7] | +4,8 [0,0; +11,1] |

Việc hiệu chỉnh không mù: người quyết định biết cấu hình của từng mục. Không mục nào thuộc phần chấm lại nên kappa không đổi. X0329 (A16, B2) đã được xem xét và giữ `dung_mot_phan`: câu trả lời thiếu mốc khóa áp dụng nhưng không có khẳng định mâu thuẫn với Điều 47. Các ca ranh giới khác giữ nhãn chấm mù. Nếu A13, C31 của B2 (đúng nội dung, dẫn sai căn cứ) được tính là không ảo giác thì chênh lệch ảo giác RAG cuối − B2 là −5,7 [−14,3; +2,9].

## Bằng chứng về số lần chạy test

Trên W&B của nhóm (kiểm ngày 4/12/2026), phần RAG có một run đánh giá split test, `qqbpqz91` (commit `7378688`); `iyzlcrmf` chỉ tải đáp án lên. Mã băm bốn file đáp án ghi ở hai run trùng với file trong thư mục này. Runner không tự chặn chạy lại ở thư mục hoặc phiên khác, và lần chạy không bật `--wandb` không để lại log; việc chỉ chạy một lần là cam kết quy trình, không phải bảo đảm kỹ thuật.

## Chênh lệch ghép cặp (bootstrap theo câu hỏi, 10 000 lần, CI 95%, điểm phần trăm)

| So sánh | Ảo giác (70 câu) | Đúng (63 câu) | Từ chối sai (63 câu) |
|---|---|---|---|
| RAG cuối − B2 | −8,6 [−18,6; 0,0] | +33,3 [+19,0; +47,6] | −17,5 [−28,6; −7,9] |
| RAG cuối − prompt cơ bản | −2,9 [−7,1; 0,0] | +4,8 [0,0; +11,1] | 0,0 [0,0; 0,0] |

Tính bằng `paired_bootstrap_diff_ci` (`src/metrics.py`) trên nhãn của người chấm chính sau hiệu chỉnh. CI của chênh lệch ảo giác chạm 0.

## Đồng thuận

105 mục chấm lại, 3 mục bất đồng. Cohen's kappa: cấu hình sinh 0,888 (63 cặp, 5 nhãn; nhị phân ảo giác 0,792), cấu hình trích xuất 1,0 (42 cặp).

## Tái lập tổng hợp

```bash
python scripts/grading_tool.py summarize --split test --dir docs/results/test_week5/grading \
  --extractive b1 --extractive extractive --json docs/results/test_week5/grading_test.json
python scripts/grading_tool.py summarize --split test --dir docs/results/test_week5/grading \
  --extractive b1 --extractive extractive --adjudication docs/results/test_week5/grading/adjudication.csv \
  --json docs/results/test_week5/grading_test_adjudicated.json
```

Hạn chế của lần chấm và của so sánh với B2: `docs/test_run_week5.md`, mục 1 và 5.
