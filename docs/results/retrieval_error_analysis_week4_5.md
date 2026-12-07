# Phân tích lỗi truy hồi — Tuần 4 và Tuần 5

## 1. ViQuAD Dev: rà soát 30 truy vấn trượt (cấu hình cuối không rerank)

Tái lập truy hồi trên 1.886 câu có đáp án của ViQuAD Dev bằng index hiện có (`4.101` đoạn). Cấu hình Hybrid chính thức là RRF `k=15`, **tắt rerank tiêu đề** (`rerank=False`; xem đối chiếu tắt/bật ở `docs/results/retrieval_viquad_dev.json` — bật rerank tiêu đề làm giảm nhẹ `R@20` từ `0,9597` xuống `0,9592` và khác biệt `R@5`/`MRR@10` không có ý nghĩa thống kê):

| Phương pháp | R@1 | R@3 | R@5 | R@10 | R@20 | MRR@10 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0,6607 | 0,7863 | 0,8303 | 0,8743 | 0,9072 | 0,7333 |
| Dense (BGE-M3) | 0,6416 | 0,8112 | 0,8590 | 0,9008 | 0,9401 | 0,7334 |
| Hybrid RRF (`k=15`, cấu hình cuối) | 0,7190 | 0,8574 | 0,9030 | 0,9401 | 0,9597 | 0,7977 |
| Hybrid + rerank tiêu đề (`beta=0,1`) | 0,7206 | 0,8568 | 0,9040 | 0,9401 | 0,9592 | 0,7986 |

**Cách tái lập và quy ước chỉ số câu:** toàn bộ danh sách câu trượt top-20 được trích xuất bằng `scripts/analyze_retrieval_errors.py` (không dùng tham số `--rerank`, `seed=42`) và lưu tại `docs/results/viquad_dev_top20_misses.jsonl`. `Hybrid RRF (k=15)` bỏ sót **76/1.886** câu ở top 20 (khớp `1 - 0,9597`). Trong bảng dưới:
- **`query_index`** đánh số từ `0..1885` theo đúng thứ tự duyệt 1.886 câu có đáp án của ViQuAD Dev trong `load_viquad_dev_queries_with_metadata()`.
- **`train_line_no`** là số dòng gốc (1-based) trong `data/raw/viquad_train.jsonl` để tra cứu trực tiếp câu gốc.

Mẫu gồm **30 câu** lấy ngẫu nhiên không lặp với `seed=42` từ 76 câu trượt đó. Mỗi câu được gán đúng **1 nhóm lỗi** chính sau khi đối chiếu câu hỏi, đoạn gold và kết quả top 1 (đây là phân loại định tính thăm dò, không dùng để tuning):

| `query_index` | `train_line_no` | Chủ đề gold | Câu hỏi | Chủ đề top 1 | Nhóm lỗi | Nhận xét chính |
|---:|---:|---|---|---|---|---|
| 733 | 15242 | Bạc Liêu | Trà Vinh nằm ở khu vực nào của Việt Nam? | Vườn quốc gia Phong Nha - Kẻ Bàng | Nhầm thực thể / mốc số liệu | "Trà Vinh" chỉ được nhắc lướt trong bài "Bạc Liêu" khi liệt kê đô thị ĐBSCL; cụm "khu vực ... Việt Nam" kéo sang bài địa lý khác. |
| 262 | 9540 | Louis XV của Pháp | Một trong những nguyên nhân dẫn đến Cách mạng Pháp mà đã được phát sinh vào 30 năm trước của cuộc Cách mạng là gì? | Louis XV của Pháp | Cạnh tranh trong cùng chủ đề | Gold và top 1 cùng thuộc bài "Louis XV của Pháp" nói về Cách mạng Pháp; đoạn gold viết "ba chục năm sau" thay vì "30 năm trước". |
| 1459 | 21981 | Kinh tế Hoa Kỳ | Một phần lớn quân số xuất thân từ đâu? | Mặt trận Dân tộc Giải phóng miền Nam Việt Nam | Câu hỏi mơ hồ / thiếu ngữ cảnh | Không nêu bối cảnh Mỹ hay WWII và dùng từ "quân số" thay cho "lực lượng lao động", nên bị kéo sang bài quân sự Việt Nam. |
| 1429 | 21933 | Kinh tế Hoa Kỳ | Nền kinh tế Mĩ bị trì trệ vào thời gian nào? | Nhật Bản | Paraphrase / từ hiếm | Đoạn gold dùng "suy thoái" và "Hoa Kỳ", trong khi bài "Nhật Bản" khớp trực tiếp cụm "nền kinh tế ... lâm vào trì trệ". |
| 1418 | 21916 | Kinh tế Hoa Kỳ | OECD là tên viết tắt của tổ chức nào? | Bồ Đào Nha | Nhầm thực thể / mốc số liệu | Từ viết tắt "OECD" xuất hiện ở nhiều bài quốc gia khác nhau mà câu hỏi không nêu tín hiệu riêng của Hoa Kỳ. |
| 911 | 15665 | Donald Trump | Việc làm của vị mục sư nhằm mục đích gì? | Louis XV của Pháp | Câu hỏi mơ hồ / thiếu ngữ cảnh | Tham chiếu "vị mục sư" thiếu ngữ cảnh Obama/Trump nên bị kéo sang đoạn về giáo sĩ dưới thời Louis XV. |
| 651 | 15136 | Bạc Liêu | Tác phẩm kinh điển nào đã được sáng tác ở vùng đất này? | Nhật Bản | Câu hỏi mơ hồ / thiếu ngữ cảnh | Cụm "vùng đất này" thiếu tên địa danh; từ "tác phẩm kinh điển" kéo về bài văn học Nhật Bản ("kiệt tác cổ điển"). |
| 524 | 11171 | Cách mạng Tháng Mười | Vì sao lại chỉ có 5 người chết trong cuộc nổi dậy này? | Nhà Hán | Câu hỏi mơ hồ / thiếu ngữ cảnh | Tham chiếu "cuộc nổi dậy này" thiếu tên sự kiện và dùng chữ số "5" thay cho chữ "năm", kéo về bài lặp từ "nổi dậy". |
| 1576 | 22161 | Kinh tế Hoa Kỳ | Người Mĩ có quyền lợi gì hơn so với người dân các quốc gia khác? | Kinh tế Hoa Kỳ | Cạnh tranh trong cùng chủ đề | Top 1 và gold đều thuộc bài "Kinh tế Hoa Kỳ"; diễn đạt "quyền lợi" không bám sát cụm "chăm sóc y tế". |
| 283 | 9567 | Louis XV của Pháp | Ai là thủ lĩnh tại Công quốc Lorraine? | Louis XV của Pháp | Cạnh tranh trong cùng chủ đề | Cả gold và top 1 đều thuộc bài "Louis XV của Pháp" và đều nhắc Công quốc Lorraine cùng Stanisław. |
| 1840 | 25891 | Nam Đại Dương | Những nhân tố gì đã ảnh hưởng tới sự phân bố của chúng? | Lịch sử thế giới | Câu hỏi mơ hồ / thiếu ngữ cảnh | Đại từ "của chúng" không xác định đối tượng sinh vật biển vùng cực nên bị kéo sang chủ đề lịch sử tổng quát. |
| 1724 | 22395 | Kinh tế Hoa Kỳ | Loại giấy tờ nào bảo vệ quyền làm chủ đối với phát minh? | Hồ Quý Ly | Paraphrase / từ hiếm | Paraphrase "giấy tờ ... quyền làm chủ phát minh" thay cho "giấy phép bảo hộ quyền sở hữu trí tuệ", cộng thêm thiếu bối cảnh Mỹ. |
| 1415 | 21911 | Kinh tế Hoa Kỳ | Nước nào ở Nam Mĩ là đối tác thương mại lớn của Mĩ? | Nam Bộ (Việt Nam) | Nhầm thực thể / mốc số liệu | Cụm "Nam Mĩ / thương mại" bị kéo sang bài "Nam Bộ (Việt Nam)" ("Tây Nam Bộ / buôn bán, giao thương"). |
| 1860 | 25921 | Nam Đại Dương | Quần đảo Aukland tọa lạc ở đâu? | Đảo Wake | Lỗi chính tả / chất lượng câu hỏi | Sai chính tả tên riêng "Aukland" (đúng là "Auckland") làm mất khớp BM25 và kéo sang thực thể đảo khác ("tọa lạc", "quần đảo"). |
| 1430 | 21934 | Kinh tế Hoa Kỳ | Tỉ lệ người không có việc làm tại Mĩ năm 2017 lầ bao nhiêu? | Mali | Paraphrase / từ hiếm | Diễn đạt "người không có việc làm" thay cho "tỷ lệ thất nghiệp" (kèm lỗi gõ "lầ") nên bị đoạn thống kê dân số Mali cạnh tranh. |
| 1470 | 21995 | Kinh tế Hoa Kỳ | Cuộc khủng hoảng nào ngiêm trọng thứ ba trong lịch sử Mĩ? | Lịch sử Hoa Kỳ | Nhầm thực thể / mốc số liệu | Bài "Lịch sử Hoa Kỳ" cạnh tranh trực tiếp cụm "khủng hoảng"; đoạn gold liệt kê thứ hạng suy giảm GDP (5%, 3,7%, 3,1%) thay vì ghi "thứ ba" (kèm lỗi gõ "ngiêm"). |
| 167 | 9414 | Louis XV của Pháp | Các khu vực nào đã bị quân đội Hungary tiến vào? | Đế quốc Ottoman | Nhầm thực thể / mốc số liệu | Từ khóa "Hungary" và "quân đội" kéo mạnh sang bài "Đế quốc Ottoman" chuyên bàn về chiến dịch tại Hungary. |
| 1837 | 25888 | Nam Đại Dương | Cuộc điều tra diễn ra vào thời gian nào? | Michael Jackson | Câu hỏi mơ hồ / thiếu ngữ cảnh | Cụm "Cuộc điều tra" quá chung, không nêu lĩnh vực sinh học biển nên bị kéo sang bài có từ "cuộc điều tra" lặp nhiều. |
| 554 | 11220 | Cách mạng Tháng Mười | Có bao nhiêu nước đế quốc can thiệp vũ trang vào Xô Viết? | Chiến tranh Triều Tiên | Nhầm thực thể / mốc số liệu | Câu hỏi dùng tên "Xô Viết" trong khi đoạn gold viết "nhà nước Bolshevik", khiến tín hiệu "Liên Xô / can thiệp" kéo sang bài Chiến tranh Triều Tiên. |
| 1510 | 22057 | Kinh tế Hoa Kỳ | Vấn đề nào đáng lo ngại ở Mĩ? | Mali | Câu hỏi mơ hồ / thiếu ngữ cảnh | Câu hỏi quá rộng; cụm "vấn đề ... đáng lo ngại" khớp nguyên văn đoạn về chính sách đối ngoại của Mali (có nhắc Hoa Kỳ). |
| 1486 | 22021 | Kinh tế Hoa Kỳ | Cộng đồng dân tộc thiểu số chiếm bao nhiêu phần trăm dân số Mĩ? | Việt Nam | Nhầm thực thể / mốc số liệu | Cụm "dân tộc thiểu số / chiếm ... phần trăm dân số" kéo về đoạn nhân khẩu học chi tiết của bài "Việt Nam". |
| 1497 | 22041 | Kinh tế Hoa Kỳ | Những người Mĩ dần rời bỏ ngành kinh tế nào? | Cộng hòa Síp | Paraphrase / từ hiếm | Đoạn gold chỉ nêu tỉ lệ lao động nông nghiệp giảm từ 10–15% xuống dưới 5% chứ không dùng cụm "rời bỏ ngành kinh tế". |
| 1442 | 21952 | Kinh tế Hoa Kỳ | Mĩ thamg gia vao cuộc chiến tranh nào? | Kinh tế Hoa Kỳ | Cạnh tranh trong cùng chủ đề | Top 1 và gold đều thuộc bài "Kinh tế Hoa Kỳ" và đều nhắc WWII (câu hỏi đồng thời có lỗi gõ "thamg gia vao"). |
| 1253 | 17216 | Trung Quốc Quốc dân Đảng | Trong suốt chiến tranh đã có cuộc xung đột giữa ai? | Chiến tranh Triều Tiên | Câu hỏi mơ hồ / thiếu ngữ cảnh | Không nêu tên cuộc chiến hay quốc gia nên cụm "trong suốt chiến tranh / xung đột" kéo sang bài Chiến tranh Triều Tiên. |
| 1680 | 22323 | Kinh tế Hoa Kỳ | Miền nào của Mỹ phát triển và nhộn nhịp hơn? | Lịch sử Hoa Kỳ | Paraphrase / từ hiếm | Cụm "phát triển và nhộn nhịp hơn" không có trong đoạn gold ("cơ hội kinh tế ... tại các thành phố phía Bắc"). |
| 1802 | 25833 | Nam Đại Dương | Những cơ sở vật chất nào đã được điều động? | Đại học New York | Câu hỏi mơ hồ / thiếu ngữ cảnh | Thiếu hoàn toàn bối cảnh thám hiểm Nam Cực và dùng cụm "cơ sở vật chất" (gold viết "hải quân, ba máy bay, và những chú chó"), khớp thẳng vào bài NYU. |
| 1465 | 21989 | Kinh tế Hoa Kỳ | Ai là người góp phần giúp đỡ các chính trị gia? | Pháp | Câu hỏi mơ hồ / thiếu ngữ cảnh | Không nêu bối cảnh kinh tế Mỹ; cụm "giúp đỡ / góp phần" kéo về đoạn Cách mạng Pháp/Mỹ trong bài "Pháp". |
| 1798 | 25826 | Nam Đại Dương | Mục đích thật sự của chiến dịch này được cho là gì? | Chiến tranh Đông Dương | Câu hỏi mơ hồ / thiếu ngữ cảnh | Đại từ "chiến dịch này" không nêu tên Highjump/Nam Cực nên kéo sang một chiến dịch quân sự khác có cụm "mục đích ... được cho là". |
| 86 | 9305 | Louis XV của Pháp | Sản phẩm nào đã nhận đượcsự  tài trợ từ nhà vua? | Edward I của Anh | Câu hỏi mơ hồ / thiếu ngữ cảnh | Không nêu "nhà vua" nào, "sản phẩm" thay cho "bản đồ" và có lỗi gõ dính chữ ("đượcsự"), kéo sang bài Edward I ("Nhà Vua / trợ cấp"). |
| 519 | 11162 | Cách mạng Tháng Mười | Các mục tiêu di động là mục tiêu của ai? | Chiến tranh Đông Dương | Câu hỏi mơ hồ / thiếu ngữ cảnh | Thiếu bối cảnh Cung điện Mùa Đông; từ "mục tiêu" lặp lại trong câu hỏi làm kéo về bài Chiến tranh Đông Dương. |

**Tổng hợp phân bố lỗi (trên 76 câu trượt và mẫu 30 câu):**
- **Tập trung theo bài viết:** trong toàn bộ **76 câu trượt** top-20, bài `"Kinh tế Hoa Kỳ"` chiếm **43/76** câu (`56,6%`), tiếp theo là `"Louis XV của Pháp"` (`8`), `"Nam Đại Dương"` (`6`), `"Cách mạng Tháng Mười"` (`5`), `"Donald Trump"` (`5`), `"Bạc Liêu"` (`4`), `"Trung Quốc Quốc dân Đảng"` (`3`) và `"Cục Điều tra Liên bang"` (`2`). Trong mẫu 30 câu (`seed=42`), `"Kinh tế Hoa Kỳ"` chiếm **14/30** (`46,7%`), `"Nam Đại Dương"` (`5`), `"Louis XV của Pháp"` (`4`), `"Cách mạng Tháng Mười"` (`3`), `"Bạc Liêu"` (`2`), `"Donald Trump"` (`1`), `"Trung Quốc Quốc dân Đảng"` (`1`).
- **Phân bố theo nhóm lỗi trên mẫu 30 câu (tổng = 30):**
  - `Câu hỏi mơ hồ / thiếu ngữ cảnh`: **13/30**
  - `Nhầm thực thể / mốc số liệu`: **7/30**
  - `Paraphrase / từ hiếm`: **5/30**
  - `Cạnh tranh trong cùng chủ đề`: **4/30**
  - `Lỗi chính tả / chất lượng câu hỏi`: **1/30** (câu 1860 gõ sai tên riêng `"Aukland"`; ngoài ra các câu 1430, 1470, 1442, 86 cũng có lỗi gõ phụ bên cạnh nguyên nhân chính đã phân loại).
- ViQuAD dùng các đoạn văn thuần tiếng Việt, vì vậy lỗi bảng biểu và lệch ngôn ngữ không phải nguyên nhân chính của mẫu này.

---

## 2. Hai kho kiểm thử: ViQuAD Public Test và Miền Quy chế Test (Bảng 2 đầy đủ)

Sau khi mở khóa hai tập kiểm thử ở Tuần 5, kết quả đánh giá retrieval đầy đủ (`R@1/3/5/10/20` và `MRR@10`) đã được ghi nhận và tái lập trên từng nhánh tương ứng:
- **ViQuAD Public Test** (`docs/results/retrieval_viquad_test.json`, PR #42, W&B run `6gjjwa18`, `2.653` câu hợp lệ trên kho `4.658` đoạn gộp train + validation, `rrf_k=15`).
- **Miền Quy chế Test** (`docs/results/retrieval_domain_test.json`, PR #41, W&B run `x29cp80g`, `63` câu trong phạm vi trên `216` đoạn Quy chế, `rrf_k=60`; 7 câu ngoài phạm vi trong 70 câu gốc được loại khi chấm Recall/MRR theo quy ước).

### 2.1. Tổng hợp chỉ số retrieval trên hai kho kiểm thử

| Kho kiểm thử | Phương pháp | R@1 | R@3 | R@5 | R@10 | R@20 | MRR@10 |
|---|---|---:|---:|---:|---:|---:|---:|
| ViQuAD Test (`N=2.653`) | BM25 | 0,6517 | 0,8017 | 0,8440 | 0,8888 | 0,9197 | 0,7347 |
| ViQuAD Test (`N=2.653`) | Dense (BGE-M3) | 0,6691 | 0,8240 | 0,8726 | 0,9205 | 0,9476 | 0,7566 |
| ViQuAD Test (`N=2.653`) | **Hybrid RRF (`k=15`)** | **0,7233** | **0,8654** | **0,9088** | 0,9480 | **0,9725** | **0,8034** |
| ViQuAD Test (`N=2.653`) | Hybrid + Rerank Title (`k=15`) | 0,7230 | 0,8643 | 0,9080 | **0,9484** | 0,9725 | 0,8030 |
| Miền Quy chế Test (`N=63`) | BM25 | 0,7143 | 0,8889 | 0,9365 | 0,9524 | 1,0000 | 0,8124 |
| Miền Quy chế Test (`N=63`) | Dense (BGE-M3) | 0,7302 | **0,9683** | **0,9683** | 0,9841 | 0,9841 | 0,8485 |
| Miền Quy chế Test (`N=63`) | **Hybrid RRF (`k=60`)** | **0,8254** | **0,9683** | **0,9683** | **1,0000** | **1,0000** | **0,8978** |
| Miền Quy chế Test (`N=63`) | Hybrid + Rerank Title (`k=60`) | 0,8254 | 0,9683 | 0,9683 | 1,0000 | 1,0000 | 0,8975 |

![Biểu đồ Recall@k trên hai kho kiểm thử (ViQuAD Test và Miền Quy chế Test)](test_week5/retrieval_recall_test_curves.svg)

*(Biểu đồ được sinh tự động bằng `python scripts/plot_retrieval_recall.py` từ hai tệp JSON kết quả thật trên `main`: `docs/results/retrieval_viquad_test.json` và `docs/results/retrieval_domain_test.json`.)*

### 2.2. Đối chiếu các trường hợp trượt trên Miền Quy chế Test

- Trong cấu hình `Hybrid RRF (k=60)` (PR #41, `run_eval.py` hợp nhất top-20 mỗi nhánh, lưu `per_query`), toàn bộ `63/63` câu đều xuất hiện trong **top 10** (`R@10 = 1,0000`, `R@20 = 1,0000`). Ở mức `top-3` và `top-5`, có đúng **2 câu trượt** (`R@3 = R@5 = 61/63 = 0,9683`), **cùng tập câu trượt ở top 3** (`A16`, `B06`) với lần chạy RAG ngày 3/12 (`commit 7378688`). Tuy nhiên, danh sách và thứ tự 3 đoạn top-3 giữa hai bên khác nhau ở mức ID vì RAG (`src/pipeline.py`) gọi `hybrid_retrieve(..., top_k=3)` nên chỉ hợp nhất top-3 của mỗi nhánh, còn Bảng 2 (`scripts/run_eval.py`) hợp nhất top-20 mỗi nhánh (`A16`: RAG trả về `dieu1_khoan1`, `dieu7_khoan2`, `dieu1_khoan2` còn `per_query` trả về `dieu1_khoan1`, `dieu1_khoan2`, `dieu7_khoan1`; `B06`: RAG kết thúc ở `dieu36_khoan4` còn `per_query` kết thúc ở `dieu4_khoan3`):

| ID | Gold | Hạng thực tế (Hybrid RRF `k=60`) | Top-5 ID trả về | Nhận xét |
|---|---|---:|---|---|
| `A16` | `dieu47_khoan1` (Điều 47, Khoản 1) | **8** | `dieu1_khoan1`, `dieu1_khoan2`, `dieu7_khoan1`, `dieu19_khoan1`, `dieu7_khoan2` | Câu hỏi về khóa áp dụng bị kéo về các điều phạm vi/quy định chung (Điều 1, Điều 7, Điều 19) trước khi chạm Điều 47 ở hạng 8. |
| `B06` | `dieu5_khoan2` (Điều 5, Khoản 2) | **10** | `dieu20_khoan8_diema`, `dieu36_khoan2`, `dieu4_khoan3`, `dieu4_khoan2`, `dieu36_khoan3` | Các điều trả về đều gần chủ đề chương trình/đồ án nhưng đẩy khoản nêu trực tiếp số tín chỉ xuống hạng 10. |

- Lưu ý bổ sung: `Dense (BGE-M3)` đứng một mình đạt `R@10 = R@20 = 0,9841` (`62/63`), còn `Hybrid RRF (k=60)` đạt `1,0000` (`63/63`) ngay tại `R@10`, cho thấy kết hợp BM25 giúp kéo đúng các điều khoản chuyên biệt lên trên ngưỡng top 10.

---

## 3. Chấm lại 30% và trạng thái

`test_week5/README.md` đã ghi 105 mục được chấm lại, 3 mục bất đồng và Cohen’s kappa (cấu hình sinh 0,888; chế độ trích xuất 1,0). Vì vậy phần chấm lại đã có kết quả; không chấm lại lần nữa. Các thay đổi nhãn sau mở khóa được theo dõi riêng ở PR #38.
