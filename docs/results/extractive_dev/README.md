# Chế độ trích xuất trên 30 câu dev (kiểm tra kỹ thuật)

Kết quả của `notebooks/08_kaggle_extractive_dev_run.ipynb`, chạy trên Kaggle (Tesla T4) với dataset dựng từ commit `323599d` (truy hồi hiện hành của `main`) và checkpoint PhoBERT LR 5e-5, seed 12 của A thuộc đợt huấn luyện lịch sử (W&B `i0pttl2l`; `run_manifest.json`: fingerprint `3e04aedb82c6…`). **Đây không phải bản V2 chính thức của A** (xem mục "Checkpoint" bên dưới); số liệu cần chạy lại với V2 trước khi đưa vào báo cáo.

| File | Nội dung |
|---|---|
| `extractive_dev_answers.jsonl` | `id`, `answer` của 30 câu dev; câu từ chối là câu từ chối cố định |
| `extractive_dev_results.json` | môi trường, cấu hình, mã băm mã nguồn và gold, tổng hợp, từng câu (kèm `score_diff`, đoạn nguồn, độ trễ) |
| `extractive_dev_items.csv` | từng câu, mở được bằng bảng tính |

Cấu hình: truy hồi hybrid (BM25 + BGE-M3, RRF), top-5, `rrf_k = 60`, không xếp hạng lại theo tiêu đề, 216 chunk; trả lời khi `score_diff <= 0`, từ chối khi `score_diff > 0` (`score_diff` = điểm null nhỏ nhất trừ điểm khoảng tốt nhất).

Tổng hợp (30 câu: 27 trong phạm vi, 3 ngoài phạm vi):

| Ngưỡng | EM tất cả | F1 tất cả | EM trong phạm vi | F1 trong phạm vi | Số câu trả lời |
|---|---|---|---|---|---|
| 0,0 (cấu hình chạy) | 66,67 | 82,09 | 62,96 | 80,10 | 26 |
| -1,489326 (tinh chỉnh trên ViQuAD Dev, tính lại từ `score_diff`) | 60,00 | 75,43 | 55,56 | 72,70 | 24 |

- Khoản đúng nằm trong top-1 / top-3 / top-5 truy hồi: 25 / 27 / 27 (trên 27 câu trong phạm vi).
- Đoạn PhoBERT chọn thuộc Khoản đúng: 22/27. Năm câu còn lại (A21, A23, B21, B23, B24) có Khoản đúng ở hạng 1 (A23, B21, B23, B24) hoặc hạng 2 (A21) nhưng khoảng được chọn nằm ở đoạn khác.
- Cả 3 câu ngoài phạm vi bị từ chối (`score_diff` 19,16 / 5,08 / 7,99); câu trong phạm vi có `score_diff` cao nhất là 0,19 (C23, bị từ chối).
- Độ trễ trung vị mỗi câu: truy hồi 0,022 giây, trích xuất 0,089 giây; VRAM đỉnh 2,83 GB (chưa có Qwen).

Lưu ý khi dùng:

- Đây là 30 câu dev của bộ Gold chính thức (nhãn đã chốt, `data/gold/gold_dev.jsonl`), đã dùng để thiết kế; không đưa vào báo cáo như kết quả đánh giá cuối.
- Ngưỡng 0 không được chọn trên 30 câu này. Dòng tính lại với ngưỡng ViQuAD chỉ để tham khảo: chênh hai câu (A26 và C19 chuyển từ đúng sang bị từ chối), chưa đủ để kết luận ngưỡng ViQuAD có chuyển được sang miền Quy chế hay không. Ở đây `score_diff` là điểm null nhỏ nhất trên 5 đoạn trừ điểm khoảng tốt nhất trên 5 đoạn, khác với phân bố trên từng đoạn đơn nơi ngưỡng ViQuAD được chọn.
- B1 hiện hành của A (`docs/results/b1_domain_dev.md` trên `main`: BM25 top-3, cùng 216 chunk, cùng checkpoint, ngưỡng 0) đạt EM 70,00 / F1 86,73 (trong phạm vi: EM 66,67 / F1 85,25), cao hơn kết quả ở đây (chênh một câu về EM). Hai bên chỉ khác cấu hình truy hồi (BM25 top-3 so với hybrid top-5); 30 câu chưa đủ để kết luận cấu hình nào tốt hơn.
- Năm câu chọn nhầm đoạn chưa phân biệt được giữa điểm logit chưa hiệu chỉnh giữa các đoạn và lỗi đọc trong đoạn: ở A21, B21 và B23, đoạn được chọn cùng Điều với đoạn đúng nhưng khác Khoản, với `score_diff` rất âm (A21 -8,22; B23 -10,15), tức không sát ngưỡng.
- Lần chạy này thay lần chạy trước (mã `main` lúc đó, RRF xếp BM25 trước khi đồng điểm). Đổi tie-break làm top-5 đổi thứ tự ở 21/30 câu nhưng không đổi câu trả lời, nhãn từ chối, EM và F1 của câu nào; thay đổi duy nhất là số câu có Khoản đúng ở hạng 1 (24 lên 25) và `score_diff` của hai câu (B33 từ 3,66 lên 5,08; C22 từ -4,65 lên -4,53).
- Mã băm trong `code_snapshot` và `gold_dev_sha256_12` tính trên file có xuống dòng CRLF (dataset được dựng bằng `git archive` trên Windows). Sau khi chuẩn hóa xuống dòng, mọi file khớp commit `323599d`.
- Trường `config.checkpoint` trong file kết quả đã commit được thay tên tài khoản Kaggle bằng `<kaggle-user>` sau lần chạy. Notebook 08 hiện hành chỉ ghi hai thành phần cuối của đường dẫn, kiểm mã băm mã nguồn, gold và PDF với commit `323599d` trước khi chạy, và ghi thêm `hash_eol_recorded`, `code_snapshot_lf`, `gold_dev_sha256_12_lf`, `dataset_commit`, `pdf_sha256` (file kết quả đã commit không có các khóa này).

## Checkpoint

Mã băm SHA-256 từng file nằm ở `extractive_dev_results.json`, mục `config.checkpoint_sha256`; so sánh với V2 ở `config.checkpoint_vs_official_v2`.

| | Lần chạy này (lịch sử, `i0pttl2l`) | V2 chính thức (`A_QA_V2_FINAL_FOR_C.zip`, `j212ro7f`) |
|---|---|---|
| `model.safetensors` | `9b03a67fd6ef…` | `91da676e6e34…` |
| `qa_head.pt` | `1226eccb3969…` | `9d322cc56b09…` |
| `config.json` | `96a398dc1fd0…` | `5266845f82fe…` |
| `tokenizer_config.json` | `e6a9eb7dfcdc…` | `1ab8f3d8190e…` |
| `special_tokens_map.json` | không có | `d05497f1da52…` |
| `added_tokens.json`, `bpe.codes`, `vocab.txt`, `qa_config.json`, `qa_dropout.pt` | giống V2 | giống |

- Mã băm của lần chạy này được tính sau đó trên zip gốc A gửi (`phobert_qa_lr5e-5_seed12_FULL (2).zip`) và trên bản giải nén dùng để dựng Dataset Kaggle; hai bản khớp từng file. Notebook 08 lúc chạy chưa ghi mã băm nên chưa kiểm trực tiếp bản trên Kaggle. Từ bản notebook hiện tại, mã băm và kết quả so với V2 được ghi ngay lúc chạy.
- V2 đạt EM 54,91 / F1 70,34 trên ViQuAD Dev (ngưỡng 0,2480, tinh chỉnh trên Dev); checkpoint lịch sử có F1 69,93 ở epoch 3 (`history.json`, ngưỡng và cách đo khác nên không so trực tiếp). B1 của chính V2 trên 30 câu dev (BM25 top-3, ngưỡng 0) là EM 63,33 / F1 78,98, thấp hơn B1 ở mục "Lưu ý" trên (70,00 / 86,73, checkpoint lịch sử). Hai bộ số này chưa so được với kết quả hybrid top-5 ở đây vì khác checkpoint.
- Ngưỡng trên dòng "tinh chỉnh trên ViQuAD Dev" của bảng tổng hợp (-1,489326) thuộc checkpoint lịch sử. Notebook 08 hiện hành dùng ngưỡng của V2 (0,2479505539, `docs/results/qa_v2`), nên dòng này đổi khi chạy lại.
- Kết quả với checkpoint V2 và top-3 đã có ở nhánh `rag/final-config-script` (PR #35, `docs/results/extractive_dev/`; commit `1367360`): EM/F1 tất cả 63,33 / 79,35 ở ngưỡng 0. Các số trong file này thuộc checkpoint lịch sử và top-5, được thay bằng bản đó khi PR #35 được merge; không dùng so sánh với B1 của V2 (63,33 / 78,98). File kết quả của PR #35 không ghi `checkpoint_sha256`; danh tính V2 dựa vào README của nó, và `vi-qa-rag-final.zip` (Dataset mã nguồn kèm checkpoint) có `best_model` trùng mã băm V2.
