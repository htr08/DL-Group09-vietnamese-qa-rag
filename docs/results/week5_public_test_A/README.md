# Kết quả đọc hiểu trích xuất Tuần 5

Public Test trên snapshot 3.814 câu: PhoBERT EM/F1 61,04/72,01; XLM-R 52,86/63,09. Ngưỡng giữ từ Dev. Chênh lệch F1 ghép cặp 8,92 điểm phần trăm (CI 95% 7,44–10,40). Đây là kết quả đánh giá chính thức, độc lập với rà soát nhãn.

## Rà soát bổ sung (Revision 2, có điều kiện)

Mẫu 270 câu, 13 tầng, trọng số 3.814. Đã nhận đủ 81 phiếu A/C (70+11), 189 ngoài mẫu. Kappa trước phân xử: PhoBERT 0,693; XLM-R 0,615; Gold 0,115. Phân xử 52 tiêu chí thuộc 27 ID: 50 đề xuất được C đồng ý, 2 do B phân xử, cập nhật 27 nhãn theo yêu cầu A. A, B, C đã thảo luận và thống nhất Revision 2 (theo xác nhận tại review PR #44 ngày 07/12/2026). Gold: 220 hợp lệ, 47 cần sửa, 3 chưa chắc theo Revision 2; không dùng để kết luận chất lượng ViQuAD. Xem [nhật ký phân xử](reproducibility/revision_2_adjudication.csv) và [quy trình](reproducibility/review_procedure.md).

Tỷ lệ ĐÚNG có trọng số theo hai kịch bản: PhoBERT 78,16--80,62%; XLM-R 68,93--71,76%. Tỷ trọng False Answer trong lỗi đủ điều kiện: PhoBERT 31,37--40,30%; XLM-R 30,33--38,12%. Hai kịch bản là giữ Revision 2 và áp dụng 15 đề xuất NoAns, không phải CI. Còn 118 lượt HasAns EM=0/ĐÚNG (109 ngoài phạm vi 52 tiêu chí) và 189 cờ bằng chứng Gold nguồn dạng câu mẫu (9 ID có căn cứ Gold riêng trong lượt này). Chưa kiểm toán ngữ nghĩa đầy đủ; kết quả là phân tích có điều kiện.

## Tái lập và hồ sơ

- [Thiết lập và thời gian huấn luyện PhoBERT/XLM-R (W&B training runs)](reproducibility/training_setup_wandb.json).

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
