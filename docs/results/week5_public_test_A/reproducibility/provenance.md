# Nguồn gốc thực nghiệm Tuần 5

- Commit mã nguồn ghi nhận: `1fe16cb9c6ae4314fdf549436d78942fc619f7a8`; 79 file. SHA256 cây chuẩn LF: `e09900c17498207fd38710b31d75682f3f91db33de63c61be934adbd5d85bcd0`.
- Revision dữ liệu: `406f09a45cc106a8f7b7fd0c25078883fe58cb1f`; 3.814 câu, 19 tiêu đề. Kiểm tra 29/29 checksum của evidence đã khớp.
- Ngưỡng chọn trên Dev: PhoBERT 0.2479505539, XLM-R 0.5627174377; số feature 4.153 và 4.954. Không đổi điểm EM/F1 hoặc ngưỡng theo kết quả rà soát.
- `provenance/run_manifest.json` lưu lệnh thực thi, môi trường Kaggle Python 3.13.16, NumPy 2.1.3; khác môi trường trong requirements.txt (Python 3.12, NumPy 2.5.4 theo review). Không khẳng định inference độc lập phiên bản. Checkpoint không nằm trong hai ZIP.
- `provenance/` lưu summary từng mô hình, bootstrap ghép cặp, log bắt đầu/kết thúc, W&B và checksum. Run W&B: `e6fe67b4`, `35ed9bf2`; cả hai run được ghi nhận Finished theo metadata dashboard do thành viên cung cấp; config và summary khớp hồ sơ. Xem [đối chiếu W&B](wandb_verification.json). Các file `wandb_pending.json` là evidence lịch sử lúc ghi nhận run, được giữ nguyên để bảo toàn checksum; không còn biểu thị trạng thái hiện tại. Chưa kiểm tra nội dung artifact hoặc xác minh bằng API độc lập. Manifest ghi một lần hoàn tất mỗi mô hình, không chứng minh chỉ có duy nhất một lần chạy trên toàn hệ thống. Chưa có biên bản freeze trước Test; đây là sai lệch hồ sơ so với kế hoạch.

## Gói nguồn và bằng chứng
- [Shared evidence folder](https://drive.google.com/drive/folders/1RiWBy4saQdPHkC5BEtVU7jWva0GO_FRS?usp=sharing)
- [A_WEEK5_FINAL_TEST_EVIDENCE.zip](https://drive.google.com/file/d/1fNL1xQlWILzFR1rYHUI31HdnFUJ0Tpe1/view) (5,768,203 bytes); SHA-256 `dbf2eba7a3f46899ed1b10db8263c80044a0cbe962129fcf5af0da9e561edb47`.
- [A_WEEK5_SOURCE.zip](https://drive.google.com/file/d/15Y7UOC02caugo77W_krJ7na-BxL-kXgU/view) (1,846,277 bytes); SHA-256 `ae1b56bdf3b508c10083369337f24d2a0d06427ac9a331aff7af0699564db727`.

Metadata Drive đã khớp SHA256 và kích thước; quyền tải của từng reviewer chưa xác minh. Không công khai lại dữ liệu gốc.

## Tái lập

Chạy `python scripts/analyze_week5_public_test.py --help` để xem tham số đường dẫn ZIP và thư mục kết quả. Giữ ZIP ngoài Git. File `provenance/evidence_archive_sha256sums.json` là danh mục trong ZIP; `provenance/local_checksums.json` là checksum các file thực có trong thư mục provenance.
