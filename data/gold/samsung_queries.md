# Bộ câu hỏi tiếng Việt - Miền phụ Samsung Galaxy S24 (Thí nghiệm Lệch ngôn ngữ)

Bộ dữ liệu gồm **27 câu hỏi tiếng Việt** được xây dựng dựa trên 2 tài liệu thông số kỹ thuật tiếng Anh của Samsung Galaxy S24:
1. `data/domain/samsung_galaxy_s24_128gb_device_specs.pdf` (5 trang, 5 chunks)
2. `data/domain/samsung_galaxy_s24_specifications.pdf` (3 trang, 4 chunks sau khi chia cửa sổ trượt max 200 từ, stride 180)
Tổng số chunk được đánh chỉ mục trong kho: **9 chunks**.

## 1. Phân công và trạng thái gán nhãn
- **Người tạo câu hỏi và gắn nhãn (Role B - Retrieval Engineer):** Nguyễn Bá Hiển
- **Kiểm tra độc lập (Role C):** Nguyễn Thị Hiền Trang, ngày 2026-11-29.
- **Kết quả kiểm tra:** 27/27 câu trùng chunk nguồn; không lệch `in_scope` và không có câu hỏi bị đánh dấu mơ hồ. Bốn câu S09, S18, S25, S26 có đáp án được chuẩn hóa theo phiếu kiểm nhận (`No`, `No`, `No`, `Yes`).
- **Nguồn kiểm tra:** `phieu_kiem_nhan.csv` và `bao_cao_kiem_nhan.md`, đối chiếu nhãn tại commit `ce64b9c`.
- **Trạng thái:** Đã kiểm tra độc lập (`reviewed`). Các nhãn phân tầng token bên dưới được tính lại bằng script, không phải trường được kiểm tra trong phiếu.
- **Mục đích thí nghiệm:** Đánh giá truy hồi liên ngôn ngữ (câu hỏi tiếng Việt, tài liệu tiếng Anh) bằng BM25, Dense (BGE-M3) và Hybrid RRF.

---

## 2. Nhãn trùng token và nhóm thuật ngữ trong câu hỏi
Hai nhãn được tách riêng vì "câu hỏi có thuật ngữ Latinh" không đồng nghĩa với "thuật ngữ đó trùng với chunk gold":

1. **`token_overlap_level`** được tính bằng `scripts/classify_samsung_queries.py` từ token của câu hỏi và toàn văn các chunk gold. `none` (2 câu): S16, S24; `brand_only` (10 câu): S01, S03, S04, S06, S07, S09, S14, S15, S19, S25; `technical_loanword` (15 câu): S02, S05, S08, S10, S11, S12, S13, S17, S18, S20, S21, S22, S23, S26, S27. Các token giao nhau được lưu trong `token_overlap_tokens`.
2. **`query_latin_term_group`** phân loại thành phần câu hỏi, độc lập với việc thuật ngữ có xuất hiện trong chunk gold hay không. Từ vựng kỹ thuật, đơn vị và viết tắt được xác định bởi danh sách trong script. `none` (1 câu): S16; `brand_only` (8 câu): S01, S03, S04, S06, S07, S15, S24, S25; `technical_loanword` (18 câu): S02, S05, S08, S09, S10, S11, S12, S13, S14, S17, S18, S19, S20, S21, S22, S23, S26, S27.

Vì vậy, S09 (`MicroSD`) và S19 (`USD`) thuộc nhóm câu hỏi có thuật ngữ Latinh dù các từ này không trùng chunk gold; mức overlap thực tế của chúng là `brand_only`. Phân tầng kết quả theo nhóm câu hỏi là phân tích khám phá, được xác định sau khi xem benchmark; không dùng để khẳng định quan hệ nhân quả hay tổng quát hóa về năng lực ngôn ngữ.

> **Lưu ý về các câu hỏi có đáp án ở nhiều chunk (`relevant_ids`):**
> Có 8/27 câu (S09, S10, S11, S12, S13, S25, S26, S27) có thông tin xuất hiện ở cả hai tài liệu hoặc nằm ở vùng giao nhau giữa 2 cửa sổ trượt. Pipeline đánh giá hỗ trợ tính hit (Recall@k, MRR@k) khi trúng bất kỳ chunk hợp lệ nào trong danh sách `relevant_ids`.

---

## 3. Danh sách 27 câu hỏi và nhãn căn cứ chi tiết

| ID | Mức trùng token với chunk gold | Câu hỏi tiếng Việt | Chunk ID nguồn hợp lệ (`relevant_ids`) | Đoạn trích nguyên văn trong chunk (`evidence_text`) | Đáp án (`answer`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **S01** | Chỉ trùng tên máy | Samsung Galaxy S24 được phát hành chính thức vào ngày tháng năm nào? | `s24_samsung_galaxy_s24_specifications_p001_w0` | LAUNCH Status Release 2024, January 24 | 2024, January 24 |
| **S02** | Có từ mượn kỹ thuật | Màn hình của Samsung Galaxy S24 có độ sáng tối đa là bao nhiêu nits? | `s24_samsung_galaxy_s24_specifications_p001_w0` | DISPLAY Type Dynamic LTPO AMOLED 2X, 120Hz, HDR10+, 2600 nits (peak) | 2600 nits (peak) |
| **S03** | Chỉ trùng tên máy | Màn hình và mặt lưng của Samsung Galaxy S24 được bảo vệ bởi loại kính cường lực nào? | `s24_samsung_galaxy_s24_specifications_p001_w0` | Protection Corning Gorilla Glass Victus 2 | Corning Gorilla Glass Victus 2 |
| **S04** | Chỉ trùng tên máy | Samsung Galaxy S24 đạt tiêu chuẩn chống bụi và kháng nước cấp độ mấy? | `s24_samsung_galaxy_s24_specifications_p001_w0` | IP68 dust/water resistant (up to 1.5m for 30 min) | IP68 dust/water resistant (up to 1.5m for 30 min) |
| **S05** | Có từ mượn kỹ thuật | Tại thị trường Mỹ, Canada và Trung Quốc, máy sử dụng vi xử lý chipset nào? | `s24_samsung_galaxy_s24_specifications_p001_w0` | Chipset Qualcomm SM8650-AC Snapdragon 8 Gen 3 (4 nm) - USA/Canada/China | Qualcomm SM8650-AC Snapdragon 8 Gen 3 (4 nm) |
| **S06** | Chỉ trùng tên máy | Phiên bản quốc tế của Samsung Galaxy S24 được trang bị bộ vi xử lý nào? | `s24_samsung_galaxy_s24_specifications_p001_w0` | Exynos 2400 (4 nm) - International | Exynos 2400 (4 nm) |
| **S07** | Chỉ trùng tên máy | Khung kim loại của Galaxy S24 sử dụng vật liệu gì để tăng khả năng chống rơi và trầy xước? | `s24_samsung_galaxy_s24_specifications_p001_w0` | Armor aluminum 2 frame with tougher drop and scratch resistance (advertised) | Armor aluminum 2 frame |
| **S08** | Có từ mượn kỹ thuật | Galaxy S24 phiên bản bộ nhớ trong 128GB sử dụng chuẩn chip nhớ UFS nào? | `s24_samsung_galaxy_s24_specifications_p001_w1` | UFS 3.1 - 128GB only | UFS 3.1 |
| **S09** | Chỉ trùng tên máy | Samsung Galaxy S24 có hỗ trợ khe cắm thẻ nhớ mở rộng MicroSD không? | `s24_samsung_galaxy_s24_specifications_p001_w0`<br>`s24_samsung_galaxy_s24_specifications_p001_w1` | MEMORY Card slot No | No |
| **S10** | Có từ mượn kỹ thuật | Bộ xử lý đồ họa GPU trên phiên bản quốc tế của Galaxy S24 có tên là gì? | `s24_samsung_galaxy_s24_specifications_p001_w0`<br>`s24_samsung_galaxy_s24_specifications_p001_w1` | Xclipse 940 - International | Xclipse 940 |
| **S11** | Có từ mượn kỹ thuật | Camera tele của Samsung Galaxy S24 hỗ trợ mức zoom quang học bao nhiêu x? | `s24_samsung_galaxy_s24_specifications_p002`<br>`s24_samsung_galaxy_s24_128gb_device_specs_p002` | CAMERA 10 MP, f/2.4, 67mm (telephoto), 1/3.94", 1.0µm, PDAF, OIS, 3x optical zoom | 3x optical zoom |
| **S12** | Có từ mượn kỹ thuật | Camera góc rộng chính phía sau của Galaxy S24 có độ phân giải bao nhiêu megapixel? | `s24_samsung_galaxy_s24_specifications_p002`<br>`s24_samsung_galaxy_s24_128gb_device_specs_p002` | MAIN Triple 50 MP, f/1.8, 24mm (wide), 1/1.56", 1.0µm, Dual Pixel PDAF, OIS | 50 MP |
| **S13** | Có từ mượn kỹ thuật | Camera trước dùng để chụp selfie của máy có độ phân giải bao nhiêu? | `s24_samsung_galaxy_s24_specifications_p002`<br>`s24_samsung_galaxy_s24_128gb_device_specs_p002` | SELFIE Single 12 MP, f/2.2, 26mm (wide), Dual Pixel PDAF | 12 MP |
| **S14** | Chỉ trùng tên máy | Galaxy S24 hỗ trợ công nghệ sạc nhanh có dây công suất tối đa bao nhiêu Watt? | `s24_samsung_galaxy_s24_specifications_p002` | Charging 25W wired, PD3.0, 50% in 30 min (advertised) | 25W wired |
| **S15** | Chỉ trùng tên máy | Công suất tính năng chia sẻ pin không dây sạc ngược của Galaxy S24 là bao nhiêu? | `s24_samsung_galaxy_s24_specifications_p002` | 4.5W reverse wireless | 4.5W reverse wireless |
| **S16** | Không trùng token | Cảm biến vân tay của điện thoại sử dụng công nghệ gì và nằm ở vị trí nào? | `s24_samsung_galaxy_s24_specifications_p002` | FEATURES Sensors Fingerprint (under display, ultrasonic) | Fingerprint (under display, ultrasonic) |
| **S17** | Có từ mượn kỹ thuật | Hệ thống loa ngoài stereo của Galaxy S24 được tinh chỉnh âm thanh bởi hãng nào? | `s24_samsung_galaxy_s24_specifications_p002` | Tuned by AKG | Tuned by AKG |
| **S18** | Có từ mượn kỹ thuật | Điện thoại Samsung Galaxy S24 có cổng cắm tai nghe 3.5mm truyền thống không? | `s24_samsung_galaxy_s24_specifications_p002` | 3.5mm jack No | No |
| **S19** | Chỉ trùng tên máy | Mức giá khởi điểm bằng USD của Samsung Galaxy S24 được niêm yết là bao nhiêu tiền? | `s24_samsung_galaxy_s24_specifications_p003` | Price $ 799.99 / C$ 1,099.99 / £ 799.00 / € 899.00 / ₹ 79,999 | $ 799.99 |
| **S20** | Có từ mượn kỹ thuật | Theo chuẩn Châu Âu SAR EU, tỷ lệ hấp thụ bức xạ ở phần đầu của thiết bị là bao nhiêu? | `s24_samsung_galaxy_s24_specifications_p003` | SAR EU 0.87 W/kg (head) 1.35 W/kg (body) | 0.87 W/kg (head) |
| **S21** | Có từ mượn kỹ thuật | Màn hình Dynamic AMOLED của máy có khả năng hiển thị bao nhiêu triệu màu? | `s24_samsung_galaxy_s24_128gb_device_specs_p001` | 2340 x 1080 (FHD+) 16M Dynamic AMOLED 2 | 16M |
| **S22** | Có từ mượn kỹ thuật | Đối với phiên bản bộ nhớ 128GB, dung lượng lưu trữ thực tế còn trống khả dụng là bao nhiêu GB? | `s24_samsung_galaxy_s24_128gb_device_specs_p002` | 128GB 104.6GB 8GB | 104.6GB |
| **S23** | Có từ mượn kỹ thuật | Tính năng quay phim chuyển động chậm Slow Motion ở độ phân giải FHD hỗ trợ tốc độ bao nhiêu khung hình/giây? | `s24_samsung_galaxy_s24_128gb_device_specs_p002` | Yes 240fps @FHD, 120fps @UHD | 240fps @FHD |
| **S24** | Không trùng token | Thời lượng phát lại âm thanh không dây tối đa của pin Galaxy S24 có thể kéo dài bao nhiêu giờ? | `s24_samsung_galaxy_s24_128gb_device_specs_p004` | 4000 Up to 72 Up to 28 | Up to 72 |
| **S25** | Chỉ trùng tên máy | Pin của Samsung Galaxy S24 có thể tự tháo rời nắp lưng để thay thế được không? | `s24_samsung_galaxy_s24_128gb_device_specs_p004`<br>`s24_samsung_galaxy_s24_specifications_p002` | Removable Internet Usage Time(LTE) (Hours) Internet Usage Time(Wi-Fi) (Hours)<br>No Up to 25 Up to 25 | No |
| **S26** | Có từ mượn kỹ thuật | Samsung Galaxy S24 có hỗ trợ không gian làm việc giao diện máy tính Samsung DeX không? | `s24_samsung_galaxy_s24_128gb_device_specs_p005`<br>`s24_samsung_galaxy_s24_specifications_p002` | Samsung DeX Support Mobile TV<br>Yes No | Yes |
| **S27** | Có từ mượn kỹ thuật | Trọng lượng vật lý của điện thoại tính theo đơn vị gram là bao nhiêu g? | `s24_samsung_galaxy_s24_128gb_device_specs_p005`<br>`s24_samsung_galaxy_s24_specifications_p001_w0` | Weight 167 g or 168 g (5.89 oz) | 167 g or 168 g |

### Ghi chú về nguồn và đáp án
- **S23:** `answer` lấy từ thông số thiết bị cụ thể (`240fps @FHD` cho slow motion). Tài liệu thông số tổng quát liệt kê nhiều tốc độ 1080p, gồm cả 960fps, nhưng không gắn chúng rõ ràng với chế độ slow motion.
- **S27:** hai PDF không thống nhất cách ghi: tài liệu tổng quát ghi `167 g or 168 g`, còn tài liệu thiết bị ghi `168`. Gold giữ nguyên khoảng giá trị của nguồn tổng quát thay vì chọn một giá trị duy nhất.
