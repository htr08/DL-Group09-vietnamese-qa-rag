# Đánh giá truy hồi liên ngôn ngữ — Samsung Galaxy S24

Đánh giá truy vấn tiếng Việt trên kho thông số kỹ thuật tiếng Anh, thuộc thí nghiệm miền phụ ở Project Plan §3.5d. Đây không phải kết quả trên miền chính hay tiêu chí KPI.

## 1. Thiết lập và tái lập

- **Tập câu hỏi:** 27 câu trong `data/gold/samsung_queries.jsonl`.
- **Kho:** 9 chunks từ hai PDF Samsung S24; dựng bằng `scripts/build_index.py --corpus samsung`.
- **Dense:** `BAAI/bge-m3` trên CPU/PyTorch; **Hybrid:** RRF với k=15 và k=60.
- 8 câu có hai chunk gold. Hit được tính nếu kết quả chứa bất kỳ ID nào trong `relevant_ids`.
- Chạy `python scripts/run_eval.py --split samsung --method all` để dựng lại JSON và tự đồng bộ các bảng trong tài liệu này.

## 2. Kết quả và khoảng tin cậy

<!-- BEGIN GENERATED RESULTS -->
### Kết quả tổng thể

| Phương pháp | R@1 | R@3 | R@5 | R@10 | MRR@10 | Độ trễ (ms) | N |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 | 0.5185 | 0.5926 | 0.9259 | 1.0000 | 0.6370 | 0.2 | 27 |
| Dense (BGE-M3) | 0.5556 | 0.8889 | 0.9630 | 1.0000 | 0.7185 | 162.5 | 27 |
| Hybrid RRF (k=60) | 0.5185 | 0.8889 | 0.9259 | 1.0000 | 0.7121 | 163.9 | 27 |
| Hybrid RRF (k=15) | 0.5185 | 0.8889 | 0.9259 | 1.0000 | 0.7121 | 162.9 | 27 |

Kỳ vọng khi xếp hạng ngẫu nhiên, tính riêng theo số chunk gold của từng câu: R@1 = 0.1440, R@3 = 0.4074, R@5 = 0.6379, R@10 = 1.0000, R@20 = 1.0000, MRR@10 = 0.3567

#### Paired CI tổng thể

| So sánh (A − B) | Chỉ số | Ước lượng | Paired bootstrap 95% CI | Seed | Lần lấy mẫu |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dense - BM25 | R@1 | +0.0370 | [-0.2222, +0.2963] | 42 | 10000 |
| Dense - BM25 | MRR@10 | +0.0815 | [-0.1086, +0.2701] | 42 | 10000 |
| Dense - BM25 | R@5 | +0.0370 | [+0.0000, +0.1111] | 42 | 10000 |
| Hybrid (k=60) vs BM25 | R@1 | +0.0000 | [-0.1481, +0.1481] | 42 | 10000 |
| Hybrid (k=60) vs BM25 | MRR@10 | +0.0750 | [-0.0198, +0.1654] | 42 | 10000 |
| Hybrid (k=60) vs BM25 | R@5 | +0.0000 | [+0.0000, +0.0000] | 42 | 10000 |
| Hybrid (k=60) vs Dense | R@1 | -0.0370 | [-0.2593, +0.2222] | 42 | 10000 |
| Hybrid (k=60) vs Dense | MRR@10 | -0.0064 | [-0.1336, +0.1273] | 42 | 10000 |
| Hybrid (k=60) vs Dense | R@5 | -0.0370 | [-0.1111, +0.0000] | 42 | 10000 |

### Không có thuật ngữ Latinh ngoài tên máy

| Phương pháp | R@1 | R@3 | R@5 | R@10 | MRR@10 | Độ trễ (ms) | N |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 | 0.0000 | 0.0000 | 0.7778 | 1.0000 | 0.1944 | 0.3 | 9 |
| Dense (BGE-M3) | 0.5556 | 0.7778 | 0.8889 | 1.0000 | 0.6889 | 165.9 | 9 |
| Hybrid (k=60) | 0.0000 | 0.6667 | 0.7778 | 1.0000 | 0.3955 | 179.8 | 9 |

Baseline ngẫu nhiên trong nhóm: R@1 = 0.1235, R@3 = 0.3611, R@5 = 0.5864, MRR@10 = 0.3302

#### Paired CI: Không có thuật ngữ Latinh ngoài tên máy

| So sánh (A − B) | Chỉ số | Ước lượng | Paired bootstrap 95% CI | Seed | Lần lấy mẫu |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dense - BM25 | R@1 | +0.5556 | [+0.2222, +0.8889] | 42 | 10000 |
| Dense - BM25 | MRR@10 | +0.4944 | [+0.2602, +0.7194] | 42 | 10000 |
| Hybrid - Dense | R@1 | -0.5556 | [-0.8889, -0.2222] | 42 | 10000 |
| Hybrid - Dense | MRR@10 | -0.2934 | [-0.4471, -0.1368] | 42 | 10000 |
| Hybrid - BM25 | R@1 | +0.0000 | [+0.0000, +0.0000] | 42 | 10000 |
| Hybrid - BM25 | MRR@10 | +0.2011 | [+0.1106, +0.2713] | 42 | 10000 |

### Có thuật ngữ Latinh khác

| Phương pháp | R@1 | R@3 | R@5 | R@10 | MRR@10 | Độ trễ (ms) | N |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 | 0.7778 | 0.8889 | 1.0000 | 1.0000 | 0.8583 | 0.3 | 18 |
| Dense (BGE-M3) | 0.5556 | 0.9444 | 1.0000 | 1.0000 | 0.7333 | 170.4 | 18 |
| Hybrid (k=60) | 0.7778 | 1.0000 | 1.0000 | 1.0000 | 0.8704 | 169.8 | 18 |

Baseline ngẫu nhiên trong nhóm: R@1 = 0.1543, R@3 = 0.4306, R@5 = 0.6636, MRR@10 = 0.3699

#### Paired CI: Có thuật ngữ Latinh khác

| So sánh (A − B) | Chỉ số | Ước lượng | Paired bootstrap 95% CI | Seed | Lần lấy mẫu |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dense - BM25 | R@1 | -0.2222 | [-0.5556, +0.1111] | 42 | 10000 |
| Dense - BM25 | MRR@10 | -0.1250 | [-0.3278, +0.0824] | 42 | 10000 |
| Hybrid - Dense | R@1 | +0.2222 | [+0.0000, +0.4444] | 42 | 10000 |
| Hybrid - Dense | MRR@10 | +0.1370 | [+0.0037, +0.2778] | 42 | 10000 |
| Hybrid - BM25 | R@1 | +0.0000 | [-0.2222, +0.2222] | 42 | 10000 |
| Hybrid - BM25 | MRR@10 | +0.0120 | [-0.1157, +0.1324] | 42 | 10000 |
<!-- END GENERATED RESULTS -->

## 3. Phân tầng và diễn giải

Các bảng nhóm dùng `query_latin_term_group`: thuật ngữ kỹ thuật, đơn vị và viết tắt trong câu hỏi được phân loại độc lập với việc từ đó có trùng chunk gold hay không. Có 9 câu chỉ chứa tiếng Việt/tên máy và 18 câu có thuật ngữ Latinh khác; định nghĩa cùng danh sách từ được lưu trong `data/gold/samsung_queries.md` và tái tạo bằng `scripts/classify_samsung_queries.py`.

Đây là phân tích khám phá trên các nhóm nhỏ, được xác định sau khi xem benchmark; không chứng minh quan hệ nhân quả hay khả năng tổng quát hóa. Cần đọc cùng `token_overlap_level`, vốn đo giao token thực tế giữa câu hỏi và chunk gold. Ví dụ, S09 (`MicroSD`) và S19 (`USD`) có thuật ngữ Latinh trong câu hỏi nhưng chỉ trùng token tên máy với gold.

### Nhận định kết quả

Trên toàn bộ 27 câu, Dense có MRR@10 cao nhất theo điểm ước lượng, tiếp theo là Hybrid và BM25; tuy nhiên, các paired CI 95% của chênh lệch MRR@10 đều chứa 0. Với cỡ mẫu này, chưa có bằng chứng rõ để phân biệt ba phương pháp ở mức tổng thể. Chiều hướng khác nhau giữa các nhóm hậu nghiệm: ở nhóm không có thuật ngữ Latinh ngoài tên máy (n=9), Dense cao hơn BM25 và Hybrid thấp hơn Dense; ở nhóm có thuật ngữ Latinh khác (n=18), BM25 có R@1 cao hơn Dense và Hybrid có MRR@10 cao hơn Dense (Hybrid − Dense: +0.1370, 95% CI [+0.0037, +0.2778], seed 42). Cận dưới nhóm này chỉ nhỉnh hơn 0; cùng với cỡ mẫu nhỏ và việc phân nhóm hậu nghiệm, kết quả chỉ mang tính khám phá, không phải kết luận nhân quả hay tổng quát hóa.

Trong nhóm n=9, BM25 đạt R@1=0.0000 và MRR@10=0.1944, thấp hơn baseline ngẫu nhiên tương ứng (0.1235 và 0.3302). Xếp hạng BM25 là tất định; điểm BM25 có chuẩn hóa theo độ dài tài liệu và các điểm đồng hạng giữ thứ tự index. Vì vậy, kết quả trên kho 9 chunks có thể chịu ảnh hưởng của độ dài chunk và thứ tự xử lý, không thể quy riêng cho mức khớp từ.

Project Plan §3.5d dự đoán BM25 yếu hơn Dense/Hybrid trên truy vấn lệch ngôn ngữ; kết quả cần được mô tả theo số liệu quan sát, không mặc định giả thuyết được ủng hộ. Nhận định ở trên chỉ mô tả tập truy vấn này, không chứng minh giả thuyết.

## 4. Hạn chế và quy ước

- Với 9 chunks, R@10 bão hòa; baseline ngẫu nhiên được tính từ số chunk gold của từng câu (19 câu một gold, 8 câu hai gold), không giả định mỗi câu chỉ có một đáp án.
- So sánh dùng paired bootstrap trên cùng câu hỏi. Cỡ mẫu nhỏ và phân tầng hậu nghiệm khiến CI chỉ mang tính mô tả; không diễn giải việc CI chạm hoặc chứa 0 như bằng chứng tương đương.
- Dùng cùng seed bootstrap (42) cho CI tổng thể và CI theo nhóm để kết quả có thể tái lập trực tiếp.
- k=15 và k=60 hòa nhau theo MRR@10 và R@1 trong lần chạy hiện tại; giữ k=60 theo thứ tự thử nghiệm. Không chọn k dựa trên nhóm con.
- Độ trễ phụ thuộc phần cứng; lấy trực tiếp từ JSON sinh cùng lần chạy, không chép tay.
- S23 theo nguồn thông số thiết bị cụ thể; tài liệu tổng quát liệt kê nhiều tốc độ 1080p nhưng không gắn rõ với chế độ slow motion. S27 giữ đáp án `167 g or 168 g` vì hai PDF ghi khác nhau.
- Nguyễn Thị Hiền Trang (Role C) đối chiếu độc lập bộ nhãn ngày 2026-11-29 với commit `ce64b9c`; 27/27 chunk nguồn khớp. Bốn câu trả lời S09, S18, S25, S26 đã được chuẩn hóa theo phiếu kiểm nhận. Phân tầng token được tính riêng bằng script.
