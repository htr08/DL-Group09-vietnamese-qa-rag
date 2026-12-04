# Kết quả Extractive QA – Tuần 5 (Hoà)

Gói này chứa bản cập nhật phần Extractive QA và các tệp bằng chứng phục vụ báo cáo tuần 5.

## Nội dung
- `A_HOA_BAN_NHAP_EXTRACTIVE_QA_TUAN5.docx`: bản Word mới nhất do Hoà cung cấp; dùng làm bản chính.
- `EXTRACTIVE_QA_DRAFT.md`: bản Markdown được dựng lại từ nội dung Word mới để tiện đối chiếu.
- `A_HOA_270_RASOAT_LAN_CUOI.csv` và `.xlsx`: kết quả rà soát 270 câu.
- `REVIEW_270_SUMMARY.json`: tổng hợp số liệu, trọng số thiết kế và đối chiếu.
- `reproducibility/`: bảng kết quả ghép cặp, báo cáo và checksum tái lập.
- `scripts/analyze_week5_public_test.py`: script tái lập bảng ghép cặp từ gói bằng chứng đã cố định.

## Kết quả Public Test
- PhoBERT: EM 61,04%; F1 72,01%.
- XLM-R: EM 52,86%; F1 63,09%.
- Chênh lệch ghép cặp PhoBERT − XLM-R: EM 8,18 điểm phần trăm, F1 8,92 điểm phần trăm.
- Bootstrap 95% CI: EM [6,50; 9,81], F1 [7,44; 10,40].
- Phân tích mẫu 270 câu: seed 42; bốn nhóm lần lượt 120, 80, 40 và 30 câu.
- Đối chiếu 81 câu: 70 câu có đủ kết quả; 11 câu chưa đủ dữ liệu đối chiếu. Kappa chỉ tính trên 70 câu.

## Kiểm tra
- Bằng chứng gốc: 29/29 tệp đạt kiểm tra SHA-256.
- 3.814 ID duy nhất ở mỗi mô hình.
- Dự đoán gốc, bản ghi theo câu và kết quả EM/F1 khớp nhau.
- Script tái lập đã chạy thành công trên gói bằng chứng cố định.
- Không chạy lại suy luận, huấn luyện hoặc điều chỉnh ngưỡng trên Test.

## Cách đưa vào repository
Giải nén gói tại thư mục gốc repository, giữ nguyên các đường dẫn bên trong, sau đó kiểm tra bằng `git status --short`.
