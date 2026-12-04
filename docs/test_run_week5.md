# Lần chạy test và chấm mù (Tuần 5, T2–T3)

Căn cứ: `docs/project_plan.md` (mục 4.5, Bảng 3), `docs/hallucination_protocol.md`.

## 1. Cấu hình của Bảng 3

| Tên trong bảng chấm | Cấu hình | Truy hồi | Mô hình đọc / sinh | Nguồn đáp án test |
|---|---|---|---|---|
| `b1` | B1 | BM25, top-3 | PhoBERT V2, ngưỡng 0 | `run_rag_final.py`, chế độ `b1` |
| `b2` | B2 (cắt đoạn gốc) | hệ thống nền, RRF_K = 15, top-5 | gemini-2.5-flash | `docs/results/b2_gemini25flash/answers.jsonl` |
| `basic` | Qwen2.5-7B, prompt cơ bản | hybrid, top-3, `rrf_k = 60` | prompt `unconstrained` | chế độ `basic` |
| `final` | Qwen2.5-7B, prompt ràng buộc | như trên | prompt `constrained` | chế độ `generation` |
| `extractive` | Chế độ trích xuất | như trên | PhoBERT V2, ngưỡng 0 | chế độ `extractive` |

B2-cùng-chunk không chạy; báo cáo nêu trong Limitations (mục 4.7 của kế hoạch). Chênh lệch giữa `b2` và `final` gồm cả hiệu ứng cắt đoạn, embedding, số đoạn, LLM và prompt. B2 giữ nguyên prompt gốc: system prompt viết cho chuyên viên content marketing, user prompt cho phép dùng kiến thức chung khi ngữ cảnh không liên quan.

PhoBERT V2: LR 5e-5, seed 12 (`docs/results/qa_v2/README.md`). Ngưỡng 0 là mốc không tinh chỉnh; hai ngưỡng tinh chỉnh đã báo (0,248 trên ViQuAD Dev; 1,178 trên 30 câu dev miền ứng dụng, in-sample) không dùng cho test.

## 2. Điều kiện trước khi chạy test

- A, B, C xác nhận bảng ở mục 1 (experiment freeze).
- Commit dùng để dựng Dataset đã có trên GitHub, để mã băm trong kết quả tra được.
- Cổng dev của `notebooks/16_kaggle_test_run_week5.ipynb` đạt.

## 3. Chạy trên Kaggle

```bash
bash scripts/build_kaggle_dataset_test.sh <thư_mục_đích> <best_model_V2_của_A>
```

Upload thư mục thành Dataset **Private** (có `gold_test.jsonl`; runner đọc file này nhưng chỉ truyền câu hỏi vào mô hình), import notebook 16, chọn GPU T4, bật Internet, gắn secret `WANDB_API_KEY`. Chạy từng ô; đổi `RUN_TEST = True` sau khi cổng dev đạt. Kết quả: `rag_test_week5.zip`.

Run W&B của lần chạy test chỉ ghi cấu hình, mã băm và tổng hợp độ trễ; file đáp án được tải lên W&B và commit vào repo sau khi thu đủ ba phiếu. Tải zip về trước khi dừng phiên Kaggle.

Script chỉ chặn chạy lại vào cùng `--out-dir`; đổi thư mục hoặc mở phiên khác vẫn chạy được, nên "chạy một lần" được kiểm soát theo quy trình. Đã có `rag_final_test_results.json` thì không chạy lại ở phiên khác. Khóa `rag_final_test.lock` trong `--out-dir` chặn hai tiến trình chạy đồng thời vào cùng thư mục; có file đáp án mà thiếu `rag_final_test_results.json` là lần ghi bị ngắt, nhóm quyết định cách xử lý. Nếu có câu trả lời rỗng, `export` từ chối; cách xử lý (chạy lại riêng câu đó hay chấm là lỗi) do nhóm quyết định và ghi vào báo cáo.

## 4. Xuất phiếu chấm mù

Giải nén `rag_test_week5.zip` vào một thư mục ngoài repo (ví dụ `<kq>`), không mở các file đáp án. Từ gốc repo:

```bash
python scripts/grading_tool.py export --split test --seed <số riêng, không công bố> --out-dir data/grading \
  --system b1=<kq>/rag_final_test_b1_answers.jsonl \
  --system b2=docs/results/b2_gemini25flash/answers.jsonl \
  --system basic=<kq>/rag_final_test_basic_answers.jsonl \
  --system final=<kq>/rag_final_test_generation_answers.jsonl \
  --system extractive=<kq>/rag_final_test_extractive_answers.jsonl
```

70 câu × 5 cấu hình = 350 mục. Mỗi người chấm chính 23–24 câu hỏi và chấm lại khoảng 30% phần của một người khác. Gửi `sheet_A.csv` cho A, `sheet_B.csv` cho B; C điền `sheet_C.csv`. `data/grading/` đã được `.gitignore` chặn; `key.json` không mở và không gửi trong thời gian chấm. Sau khi thu đủ ba phiếu, khóa được commit cùng phiếu vào `docs/results/test_week5/grading/` để tái lập bước tổng hợp.

## 5. Chấm (T3)

- Chỉ điền cột `label` và `note`. Không sửa các cột khác: `summarize` so mã băm từng dòng. Khi dùng Excel, lưu lại ở dạng CSV UTF-8.
- Đối chiếu với đáp án gold, mã đoạn nguồn (cột `source`, dạng `D<Điều>.K<Khoản>`) và PDF Quy chế.
- Áp dụng quy tắc ở mục 1 của `docs/hallucination_protocol.md`.
- A và B không mở `docs/results/b2_gemini25flash/` hay nhánh `rag/b2-baseline` trước khi nộp phiếu.

Hạn chế của việc chấm mù, cần nêu trong Limitations:

- Đáp án B2 trên test đã có trên GitHub (nhánh `rag/b2-baseline`) từ trước khi chấm, và C là người chạy B2 nên không mù với cấu hình này.
- Văn phong làm lộ cấu hình: B2 thường dùng markdown và câu chào, các cấu hình Qwen thường kèm `[n]`, hai cấu hình trích xuất trả về một cụm ngắn. Câu trả lời được giữ nguyên văn khi xuất phiếu.
- Quy tắc 5 trừ trích dẫn Điều/Khoản sai nhưng quy tắc 8 không chấm `[n]`, nên cấu hình chỉ trích dẫn bằng số đoạn không bị trừ lỗi trích dẫn khi chấm tay. Số câu có `[n]` ngoài danh sách được đếm tự động trong `rag_final_test_results.json`.

## 6. Tổng hợp (sau khi thu đủ ba phiếu)

```bash
python scripts/grading_tool.py summarize --split test --dir data/grading \
  --extractive b1 --extractive extractive --json docs/results/test_week5/grading_test.json
python scripts/score_answers.py --split test --json docs/results/test_week5/auto_metrics.json \
  --system b1=<kq>/rag_final_test_b1_answers.jsonl \
  --system b2=docs/results/b2_gemini25flash/answers.jsonl \
  --system basic=<kq>/rag_final_test_basic_answers.jsonl \
  --system final=<kq>/rag_final_test_generation_answers.jsonl \
  --system extractive=<kq>/rag_final_test_extractive_answers.jsonl
```

Độ trễ và VRAM đỉnh nằm trong `rag_final_test_results.json` (`summary`, `env.peak_vram_gb`). VRAM đỉnh đo chung cho cả bốn cấu hình chạy trong một tiến trình, không tách theo cấu hình. Độ trễ của B2 lấy từ trường `total_s` trong `answers.jsonl` (gồm truy hồi, gọi API embedding và sinh), không so trực tiếp với độ trễ trên T4.

Khi tổng hợp Bảng 3 và 4 (T4), chênh lệch `final` − `b2` và `final` − `basic` cần CI ghép cặp theo câu hỏi (`paired_bootstrap_diff_ci` trong `src/metrics.py`); `summarize` hiện chỉ in CI của từng cấu hình.
