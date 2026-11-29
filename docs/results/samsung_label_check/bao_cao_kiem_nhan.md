# Báo cáo kiểm nhãn bộ 27 câu Samsung S24

So với nhãn của B ở commit `ce64b9c`. Phiếu: `phieu_kiem_nhan.csv`.

## Tổng hợp

| Chỉ số | Giá trị |
|---|---|
| Số câu trong phiếu | 27 |
| Chunk trùng hoàn toàn với B | 27/27 |
| B ghi thừa chunk (C tìm ít hơn) | 0 |
| B ghi thiếu chunk (C tìm nhiều hơn) | 0 |
| Chunk giao một phần / khác hẳn | 0 / 0 |
| `in_scope` lệch | 0 |
| C đánh dấu câu hỏi mơ hồ | 0 |
| F1 token đáp án trung bình (C so với B) | 0.860 |
| Câu có ít nhất một điểm cần B xem lại | 4/27 |

## Các câu cần B xem lại

### S09

- Câu hỏi: Samsung Galaxy S24 có hỗ trợ khe cắm thẻ nhớ mở rộng MicroSD không?
- Nhãn B: `s24_samsung_galaxy_s24_specifications_p001_w0, s24_samsung_galaxy_s24_specifications_p001_w1`; đáp án: No (Card slot No)
- đáp án khác (F1=0.40): C='No' | B='No (Card slot No)'

### S18

- Câu hỏi: Điện thoại Samsung Galaxy S24 có cổng cắm tai nghe 3.5mm truyền thống không?
- Nhãn B: `s24_samsung_galaxy_s24_specifications_p002`; đáp án: No (3.5mm jack No)
- đáp án khác (F1=0.33): C='No' | B='No (3.5mm jack No)'

### S25

- Câu hỏi: Pin của Samsung Galaxy S24 có thể tự tháo rời nắp lưng để thay thế được không?
- Nhãn B: `s24_samsung_galaxy_s24_128gb_device_specs_p004, s24_samsung_galaxy_s24_specifications_p002`; đáp án: No (Removable No / non-removable)
- đáp án khác (F1=0.33): C='No' | B='No (Removable No / non-removable)'

### S26

- Câu hỏi: Samsung Galaxy S24 có hỗ trợ không gian làm việc giao diện máy tính Samsung DeX không?
- Nhãn B: `s24_samsung_galaxy_s24_128gb_device_specs_p005, s24_samsung_galaxy_s24_specifications_p002`; đáp án: Yes (Samsung DeX Support: Yes)
- đáp án khác (F1=0.33): C='Yes' | B='Yes (Samsung DeX Support: Yes)'

