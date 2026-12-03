# Kết quả test miền ứng dụng (Tuần 5, T2–T3)

70 câu test (63 trong phạm vi, 7 ngoài phạm vi). Bốn cấu hình chạy một lần ngày 3/12/2026 bằng `notebooks/16_kaggle_test_run_week5.ipynb` (commit `7378688`, Tesla T4, W&B run `qqbpqz91`; file đáp án được tải lên sau khi thu đủ phiếu, run `iyzlcrmf`, artifact `rag_final_test_answers:v0`); B2 lấy từ `docs/results/b2_gemini25flash/`. Cấu hình: `docs/test_run_week5.md`, mục 1.

| File | Nội dung |
|---|---|
| `rag_final_test_*_answers.jsonl` | đáp án của `generation` (RAG cuối), `basic`, `extractive`, `b1` |
| `rag_final_test_results.json` | cấu hình, mã băm, môi trường, từng câu, độ trễ |
| `grading/` | ba phiếu đã điền và khóa ánh xạ |
| `grading_test.json` | tỷ lệ theo cấu hình, bootstrap CI 95%, kappa, mục bất đồng |
| `auto_metrics.json` | EM/F1, số câu từ chối cố định, số câu lẫn CJK |

## Bảng 3

| Cấu hình | EM | F1 | Đúng | Đúng một phần | Ảo giác | Từ chối đúng | Từ chối sai | Lẫn CJK | Độ trễ trung vị |
|---|---|---|---|---|---|---|---|---|---|
| B1: BM25 + PhoBERT | 57,14 | 67,38 | 65,1% | 4,8% | không áp dụng (7 câu sai) | 7/7 | 19,0% | không áp dụng | 0,05 s |
| B2: hệ thống nền | 0,00 | 24,02 | 58,7% | 11,1% | 11,4% [4,3; 20,0] | 5/7 | 20,6% | 0 | 4,96 s (gọi API) |
| Qwen2.5-7B, prompt cơ bản | 14,29 | 56,44 | 87,3% | 4,8% | 7,1% [1,4; 14,3] | 6/7 | 1,6% | 0 | 2,29 s |
| Qwen2.5-7B, prompt ràng buộc (cuối) | 20,63 | 59,73 | 93,7% | 1,6% | 2,9% [0,0; 7,1] | 7/7 | 1,6% | 0 | 2,11 s |
| Chế độ trích xuất | 60,32 | 72,45 | 68,3% | 1,6% | không áp dụng (11 câu sai) | 7/7 | 12,7% | không áp dụng | 0,08 s |

EM, F1, đúng, đúng một phần và từ chối sai tính trên 63 câu trong phạm vi; ảo giác tính trên 70 câu. EM/F1 của câu sinh bằng LLM chỉ để tham khảo. VRAM đỉnh 8,17 GB, đo chung cho bốn cấu hình chạy trên T4.

## Chênh lệch ghép cặp (bootstrap theo câu hỏi, 10 000 lần, CI 95%, điểm phần trăm)

| So sánh | Ảo giác (70 câu) | Đúng (63 câu) | Từ chối sai (63 câu) |
|---|---|---|---|
| RAG cuối − B2 | −8,6 [−17,1; 0,0] | +34,9 [+20,6; +49,2] | −19,0 [−30,2; −9,5] |
| RAG cuối − prompt cơ bản | −4,3 [−10,0; 0,0] | +6,3 [+1,6; +12,7] | 0,0 [0,0; 0,0] |

Tính bằng `paired_bootstrap_diff_ci` (`src/metrics.py`) trên nhãn của người chấm chính. CI của chênh lệch ảo giác chạm 0.

## Đồng thuận

105 mục chấm lại, 3 mục bất đồng. Cohen's kappa: cấu hình sinh 0,888 (63 cặp, 5 nhãn; nhị phân ảo giác 0,792), cấu hình trích xuất 1,0 (42 cặp).

## Tái lập tổng hợp

```bash
python scripts/grading_tool.py summarize --split test --dir docs/results/test_week5/grading \
  --extractive b1 --extractive extractive
```

Hạn chế của lần chấm và của so sánh với B2: `docs/test_run_week5.md`, mục 1 và 5.
