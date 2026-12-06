# Phân tích lỗi truy hồi — Tuần 4 và Tuần 5

## 1. ViQuAD Dev: rà soát 30 truy vấn trượt

Tái lập truy hồi trên 1.886 câu có đáp án của ViQuAD Dev bằng index hiện có. Cấu hình Hybrid là RRF `k=15`, rerank tiêu đề `beta=0,1`, đánh giá ở top 20. Các chỉ số tái lập khớp với `retrieval_viquad_dev.json`; không thay đổi cấu hình hoặc dùng tập test để tuning.

| Phương pháp | R@1 | R@3 | R@5 | R@20 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| BM25 | 0,6607 | 0,7863 | 0,8303 | 0,9072 | 0,7333 |
| Dense (BGE-M3) | 0,6416 | 0,8112 | 0,8590 | 0,9401 | 0,7334 |
| Hybrid RRF (`k=15`) | 0,7190 | 0,8574 | 0,9030 | 0,9597 | 0,7977 |
| Hybrid + rerank tiêu đề | 0,7206 | 0,8568 | 0,9040 | 0,9592 | 0,7986 |

Hybrid + rerank bỏ sót 77/1.886 câu ở top 20. Bảng dưới là mẫu 30 câu lấy ngẫu nhiên có seed 42 từ các câu trượt đó. Mỗi câu được gán một nhóm nguyên nhân chính sau khi đối chiếu câu hỏi, đoạn gold và tiêu đề của kết quả top 1; đây là phân loại định tính thăm dò, không dùng để tuning.

| Chỉ số câu trong Dev | Chủ đề gold | Câu hỏi | Chủ đề top 1 | Nhận xét chính |
|---:|---|---|---|---|
| 1430 | Kinh tế Hoa Kỳ | Tỉ lệ người không có việc làm tại Mĩ năm 2017 lầ bao nhiêu? | Mali | Nhầm thực thể/quốc gia; truy vấn số liệu và có lỗi gõ. |
| 1512 | Kinh tế Hoa Kỳ | Một quốc gia có thể phát triển kém bên vững từ nguyên nhân nào? | Lịch sử thế giới | Cách diễn đạt trừu tượng, ít từ khóa chung với đáp án. |
| 507 | Cách mạng Tháng Mười | Chính phủ lâm thời đã có hành động gì trước cuộc nổi dậy? | Mặt trận Dân tộc Giải phóng miền Nam Việt Nam | “Chính phủ lâm thời” dễ kéo sang một thực thể khác. |
| 1424 | Kinh tế Hoa Kỳ | Chỉ số nào chiếm gần ba phần tư GDP của Mĩ năm 2013? | Thành phố Hồ Chí Minh | Cạnh tranh số liệu GDP và thực thể địa lý. |
| 1510 | Kinh tế Hoa Kỳ | Vấn đề nào đáng lo ngại ở Mĩ? | Mali | Câu hỏi rộng, thiếu dấu hiệu nhận diện đáp án cụ thể. |
| 1459 | Kinh tế Hoa Kỳ | Một phần lớn quân số xuất thân từ đâu? | Mặt trận Dân tộc Giải phóng miền Nam Việt Nam | “Quân số” gợi nội dung quân sự, trong khi đoạn gold nói về lực lượng lao động. |
| 1530 | Kinh tế Hoa Kỳ | Tình cảnh của người nghèo khó ở Mĩ được biểu hiện như thế nào? | Kinh tế Hoa Kỳ | Có nhiều đoạn gần chủ đề nghèo đói; top 1 là đoạn khác với đoạn gold. |
| 747 | Bạc Liêu | Tình hình giao thông có sự chuyển biến như thế nào? | Thành phố Hồ Chí Minh | Thiếu thực thể Bạc Liêu trong câu hỏi nên nhầm với đoạn giao thông đô thị khác. |
| 1473 | Kinh tế Hoa Kỳ | Các nước khác đã học hỏi điều gì từ Mĩ? | Chủ nghĩa thực dân | Paraphrase “học hỏi” không khớp trực tiếp với ý về cách sản xuất hàng hóa/dịch vụ. |
| 1470 | Kinh tế Hoa Kỳ | Cuộc khủng hoảng nào ngiêm trọng thứ ba trong lịch sử Mĩ? | Lịch sử Hoa Kỳ | Cần phân biệt nhiều cuộc khủng hoảng theo thứ tự và mốc thời gian. |
| 1418 | Kinh tế Hoa Kỳ | OECD là tên viết tắt của tổ chức nào? | Bồ Đào Nha | Câu hỏi về mở rộng chữ viết tắt; tín hiệu truy vấn yếu trong đoạn gold. |
| 1577 | Kinh tế Hoa Kỳ | Chính phủ đề ra kế hoạch gì? | Thành phố Hồ Chí Minh | Câu hỏi phụ thuộc ngữ cảnh trước đó, không nêu chính phủ/chủ đề nào. |
| 1637 | Kinh tế Hoa Kỳ | Hệ quả của hai hướng đi mới là gì? | Vườn quốc gia Phong Nha - Kẻ Bàng | Cụm tham chiếu “hai hướng đi mới” cần ngữ cảnh để phân giải. |
| 1695 | Kinh tế Hoa Kỳ | Điều gì thúc đẩy tăng trưởng kình tế ở Mĩ và Châu Âu? | Lịch sử thế giới | Cụm khái quát và lỗi gõ “kình tế” làm tín hiệu truy hồi yếu. |
| 1542 | Kinh tế Hoa Kỳ | Chỉ số nào tăng nhanh ở những năm 80 của thế khĩ XX? | Kinh tế Hoa Kỳ | Câu hỏi số liệu theo thập niên, có lỗi gõ và dễ nhầm với đoạn cùng chủ đề. |
| 457 | Louis XV của Pháp | Chế độ quân chủ không còn được sự ủng hộ của nhân dân và nó là một trong những nguyên nhân dẫn đến điều gì? | Louis XVI của Pháp | Hai đoạn cùng nói về Cách mạng Pháp/quân chủ nhưng khác nội dung và nhân vật. |
| 1622 | Kinh tế Hoa Kỳ | Đặc điểm của sản phẩm nông nghiệp là gì? | Lịch sử thế giới | Câu hỏi rộng, thiếu dấu hiệu phân biệt với các đoạn về nông nghiệp khác. |
| 1228 | Trung Quốc Quốc dân Đảng | Chính sách tam đại bao gồm những gì? | Nhà Minh | Nhầm cụm “tam đại” với các khái niệm gần chữ “tam” khác. |
| 1613 | Kinh tế Hoa Kỳ | Tổ chức nào được thành lập năm 1913? | Cộng hòa Síp | Cần nối mốc năm với tổ chức cụ thể; nhiều tài liệu có mốc năm khác nhau. |
| 935 | Donald Trump | Khi nào dmdj? | Mặt trận Dân tộc Giải phóng miền Nam Việt Nam | Câu hỏi lỗi/không rõ nghĩa, khó truy hồi có ý nghĩa. |
| 1683 | Kinh tế Hoa Kỳ | Thế giới chịu ảnh hưởng và tiếp thu bởi thành phần nào? | Người | Cách hỏi mơ hồ, thiếu chủ thể/quan hệ cụ thể. |
| 936 | Donald Trump | Hdioi gì jhdhhd? | Cholesterol | Câu hỏi lỗi/không rõ nghĩa; đáp án gold cũng là một đoạn văn bị cụt. |
| 943 | Donald Trump | Số chữ kí thu được từ cuộc vận động trên là bao nhiêu? | Edward I của Anh | Tham chiếu “cuộc vận động trên” không có thông tin trong câu hỏi độc lập. |
| 1576 | Kinh tế Hoa Kỳ | Người Mĩ có quyền lợi gì hơn so với người dân các quốc gia khác? | Kinh tế Hoa Kỳ | Nhiều đoạn cùng nói về người Mỹ; diễn đạt “quyền lợi” không bám sát “chăm sóc y tế”. |
| 1540 | Kinh tế Hoa Kỳ | Tổ chức nào được thành lập để bảo đảm quyền lợi của người tiêu dùng Mĩ? | Cộng hòa Síp | Tên cơ quan chuyên biệt khó liên hệ với cách diễn đạt mô tả trong câu hỏi. |
| 1831 | Nam Đại Dương | Nhiều loai động vật tồn tại nhờ nguồn thức ăn nào? | Thực vật | Khái niệm sinh thái gần nhau; cần phân biệt thực vật phù du ở Nam Đại Dương với thực vật nói chung. |
| 1610 | Kinh tế Hoa Kỳ | Cơ quan nào của Mĩ có liên quan đến tài chính, thuế và lưu trữ tiền tệ? | Kinh tế Hoa Kỳ | Mô tả chức năng cần được nối với tên riêng “Kho bạc Mỹ”. |
| 1684 | Kinh tế Hoa Kỳ | BIểu tượng của công trình công cộng mà chinh quyền Mỹ đã xây dựng là gì? | George Washington | Gần nghĩa giữa công trình công cộng/đài tưởng niệm; có lỗi chính tả. |
| 1486 | Kinh tế Hoa Kỳ | Cộng đồng dân tộc thiểu số chiếm bao nhiêu phần trăm dân số Mĩ? | Việt Nam | Nhầm thống kê dân số giữa các quốc gia. |
| 1541 | Kinh tế Hoa Kỳ | Vấn đề nhứt nhối về vấn đề thu nhập ở Mĩ là gì? | Kinh tế Hoa Kỳ | Cùng chủ đề thu nhập nhưng paraphrase “nhức nhối” không đủ phân biệt các đoạn lân cận. |

Trong mẫu, 22/30 câu có đoạn gold thuộc bài “Kinh tế Hoa Kỳ”; đây là cụm lỗi tập trung theo bài viết. Các nhóm chính trong mẫu: câu hỏi mơ hồ/thiếu ngữ cảnh (8), nhầm thực thể hoặc mốc số liệu (8), paraphrase/từ hiếm (6), chất lượng câu hỏi (lỗi gõ hoặc không rõ nghĩa, 4), và cạnh tranh giữa các đoạn cùng chủ đề (4). ViQuAD dùng các đoạn văn tiếng Việt, vì vậy lỗi bảng và lệch ngôn ngữ không phải nguyên nhân chính của mẫu này.

## 2. Miền Quy chế: những gì có thể xác nhận từ lần test đã đóng băng

Lần chạy test RAG ngày 3/12 (`commit 7378688`, `top_k=3`) đã lưu danh sách nguồn trả về cho từng câu. So sánh các nguồn đó với Điều/Khoản gold, chỉ tính 63 câu trong phạm vi:

| Nguồn top-k trong kết quả test | R@1 | R@3 | Số câu trượt ở top 3 |
|---|---:|---:|---:|
| B1 (BM25 + PhoBERT) | 45/63 = 0,7143 | 56/63 = 0,8889 | 7 |
| RAG cuối (Hybrid) | 52/63 = 0,8254 | 61/63 = 0,9683 | 2 |

![Recall từ nguồn top-k đã lưu của lần test](test_week5/retrieval_recall_available_top3.svg)

Hai câu RAG cuối trượt ở top 3:

| ID | Gold | Nguồn trả về | Nhận xét |
|---|---|---|---|
| A16 | Điều 47, Khoản 1 | Điều 1, Khoản 1; Điều 7, Khoản 2; Điều 1, Khoản 2 | Câu hỏi về khóa áp dụng bị kéo về các điều về phạm vi/quy định chung; thiếu đúng điều khoản nêu mốc khóa. |
| B06 | Điều 5, Khoản 2 | Điều 20, Khoản 8, Điểm a; Điều 36, Khoản 2; Điều 36, Khoản 4 | Các nguồn đều gần chủ đề chương trình/đồ án nhưng bỏ sót khoản nêu trực tiếp số tín chỉ của khóa luận/đồ án. |

**Giới hạn dữ liệu:** repository hiện chỉ lưu top 3 nguồn cho hai cấu hình trên trong kết quả RAG; không có danh sách xếp hạng top 20 của từng retriever độc lập (BM25, Dense, Hybrid) trên 70 câu test. Vì vậy bảng và hình này chỉ là Recall@1/@3 có thể tái lập từ lần chạy duy nhất, không thay thế bảng retrieval test đầy đủ R@1/3/5/10/20. Không chạy lại test; cần xin file ranking đã lưu từ người chạy test nếu nhóm muốn bổ sung các mức còn thiếu.

## 3. Chấm lại 30% và trạng thái

`test_week5/README.md` đã ghi 105 mục được chấm lại, 3 mục bất đồng và Cohen’s kappa (cấu hình sinh 0,888; chế độ trích xuất 1,0). Vì vậy phần chấm lại đã có kết quả; không chấm lại lần nữa. Các thay đổi nhãn sau mở khóa được theo dõi riêng ở PR #38.
