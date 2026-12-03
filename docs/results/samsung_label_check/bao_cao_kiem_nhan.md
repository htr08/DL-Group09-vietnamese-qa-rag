# Báo cáo kiểm nhãn bộ 27 câu Samsung S24

So với nhãn của B ở commit `0592602df8dc26bf5fda4426a354deb8822af742` (`origin/main`). Phiếu: `phieu_kiem_nhan.csv`.

## Tổng hợp

| Chỉ số | Giá trị |
|---|---|
| Số câu trong phiếu | 27 |
| Chunk trùng hoàn toàn với B | 27/27 |
| B ghi thừa chunk (C tìm ít hơn) | 0 |
| B ghi thiếu chunk (C tìm nhiều hơn) | 0 |
| Chunk giao một phần / khác hẳn | 0 / 0 |
| Cột `tra_loi_duoc_tu_tai_lieu` (C) lệch với `in_scope` (B) | 0 |
| C đánh dấu câu hỏi mơ hồ | 0 |
| F1 token đáp án trung bình (C so với B) | 0.960 |
| Đáp án có văn bản khác nhau (người xác nhận khác hình thức hay khác nội dung) | 4 |
| Câu có ít nhất một điểm cần B xem lại | 4/27 |

## Các câu cần B xem lại

### S16

- Câu hỏi: Cảm biến vân tay của điện thoại sử dụng công nghệ gì và nằm ở vị trí nào?
- Nhãn B: `s24_samsung_galaxy_s24_specifications_p002`; đáp án: Fingerprint (under display, ultrasonic)
- đáp án khác nhau (F1=0.86): C='under display, ultrasonic' | B='Fingerprint (under display, ultrasonic)'

### S17

- Câu hỏi: Hệ thống loa ngoài stereo của Galaxy S24 được tinh chỉnh âm thanh bởi hãng nào?
- Nhãn B: `s24_samsung_galaxy_s24_specifications_p002`; đáp án: Tuned by AKG
- đáp án khác nhau (F1=0.50): C='AKG' | B='Tuned by AKG'

### S20

- Câu hỏi: Theo chuẩn Châu Âu SAR EU, tỷ lệ hấp thụ bức xạ ở phần đầu của thiết bị là bao nhiêu?
- Nhãn B: `s24_samsung_galaxy_s24_specifications_p003`; đáp án: 0.87 W/kg (head)
- đáp án khác nhau (F1=0.89; chỉ khác phần trong ngoặc, vẫn cần người xác nhận): C='0.87 W/kg' | B='0.87 W/kg (head)'

### S23

- Câu hỏi: Tính năng quay phim chuyển động chậm Slow Motion ở độ phân giải FHD hỗ trợ tốc độ bao nhiêu khung hình/giây?
- Nhãn B: `s24_samsung_galaxy_s24_128gb_device_specs_p002`; đáp án: 240fps @FHD
- đáp án khác nhau (F1=0.67): C='240fps' | B='240fps @FHD'

