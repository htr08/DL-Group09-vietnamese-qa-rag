# Kết quả đọc hiểu trích xuất Tuần 5

Public Test trên snapshot 3.814 câu: PhoBERT EM/F1 61,04/72,01; XLM-R 52,86/63,09. Ngưỡng giữ từ Dev. Chênh lệch F1 ghép cặp 8,92 điểm phần trăm (CI 95% 7,44–10,40). Đây là kết quả đánh giá chính thức, độc lập với rà soát nhãn.

## Rà soát bổ sung (sơ bộ)

Mẫu 270 câu, 13 tầng, trọng số 3.814. Đã nhận đủ 81 phiếu A/C (70+11), 189 ngoài mẫu. Kappa: PhoBERT 0.693; XLM-R 0.615; Gold 0.115. Gold: 217 hợp lệ, 47 cần sửa, 6 chưa chắc theo Revision 1, không phải ước lượng đáng tin cậy về chất lượng bộ dữ liệu. Nhãn cuối chưa phân xử lại.

Tỷ lệ ĐÚNG theo hai kịch bản nhãn: PhoBERT 76.72--79.18%; XLM-R 66.97--69.80%. Tỷ trọng False Answer trong lỗi đủ điều kiện: PhoBERT 29.22--38.68%; XLM-R 27.51--35.69%. Đây chỉ là độ nhạy đối với 15 đề xuất NoAns, chưa bao phủ 116 lượt HasAns và 189 bằng chứng Gold còn cần rà soát. Không dùng kết quả điểm như nhãn đã chốt.

## Tái lập và hồ sơ

Hai run W&B đã được ghi nhận Finished, config và summary khớp kết quả; xem [đối chiếu W&B](reproducibility/wandb_verification.json). Đây là xác nhận metadata dashboard do thành viên cung cấp, không phải xác minh nội dung artifact qua API.

- [Nguồn gốc, link Drive, SHA256, môi trường](reproducibility/provenance.md).
- [Quy trình và giới hạn rà soát](reproducibility/review_procedure.md).
- [Bảng thống kê, Kappa và JSON duy nhất](reproducibility/aggregate/); [phân tích độ nhạy](reproducibility/label_sensitivity.csv).
- `data/week5_review_labels_270.csv` và `reproducibility/paired_test_3814_minimal.csv` chỉ giữ ID, dự đoán, điểm và nhãn/metadata; không giữ nguyên văn câu hỏi, ngữ cảnh, Gold. Nối theo ID với `scripts/join_week5_review_context.py` ngoài Git. Nhánh sạch không mang commit chứa dữ liệu thô của nhánh cũ; không xóa lịch sử nhánh cũ.
- Tái lập bảng: `python scripts/recalculate_week5_review.py --input data/week5_review_labels_270.csv --out <thu_muc_ngoai_repo_moi> --bootstrap 10000 --seed 42`.
- Độ nhạy: `python scripts/week5_label_sensitivity.py --input data/week5_review_labels_270.csv --findings docs/results/week5_public_test_A/reproducibility/noans_semantic_review.csv --out <file_csv_moi_ngoai_repo>`.
- Báo cáo tích hợp vào các mục 02–06 và 08 của `report/final/sections/`.

## Gói nguồn và bằng chứng
- [Shared evidence folder](https://drive.google.com/drive/folders/1RiWBy4saQdPHkC5BEtVU7jWva0GO_FRS?usp=sharing)
- [A_WEEK5_FINAL_TEST_EVIDENCE.zip](https://drive.google.com/file/d/1fNL1xQlWILzFR1rYHUI31HdnFUJ0Tpe1/view) (5,768,203 bytes); SHA-256 `dbf2eba7a3f46899ed1b10db8263c80044a0cbe962129fcf5af0da9e561edb47`.
- [A_WEEK5_SOURCE.zip](https://drive.google.com/file/d/15Y7UOC02caugo77W_krJ7na-BxL-kXgU/view) (1,846,277 bytes); SHA-256 `ae1b56bdf3b508c10083369337f24d2a0d06427ac9a331aff7af0699564db727`.
