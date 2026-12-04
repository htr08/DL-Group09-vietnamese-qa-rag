# BẢN NHÁP PHẦN EXTRACTIVE QA

## Kết quả đánh giá PhoBERT và XLM-R trên UIT-ViQuAD 2.0

# 1. Phương pháp

## 1.1. Dữ liệu và thiết lập đánh giá

Thí nghiệm sử dụng UIT-ViQuAD 2.0, một bộ dữ liệu hỏi đáp tiếng Việt gồm các câu hỏi có đáp án và câu hỏi không có đáp án trong ngữ cảnh. Theo bản dữ liệu được cố định trong lần đánh giá này, tập huấn luyện ban đầu có 28.454 câu hỏi. Nhóm tách 10% số bài viết theo tiêu đề (title) làm tập phát triển, gồm 2.768 câu hỏi; phần còn lại gồm 25.686 câu hỏi được dùng để huấn luyện. Tập validation của bản dữ liệu trên Hugging Face được sử dụng làm Public Test, gồm 3.814 câu hỏi thuộc 19 bài viết, trong đó có 2.653 câu có đáp án và 1.161 câu không có đáp án.

Việc chia tập phát triển theo tiêu đề bài viết thay vì chia ngẫu nhiên theo từng câu hỏi nhằm hạn chế hiện tượng các câu hỏi thuộc cùng một đoạn văn xuất hiện đồng thời trong tập huấn luyện và tập phát triển. Kiểm tra dữ liệu ghi nhận không có giao nhau về ngữ cảnh giữa Train và Dev, không có giao nhau về ngữ cảnh giữa Train và Public Test, đồng thời không có giao nhau về tiêu đề giữa Train và Public Test. Bản dữ liệu và mã nguồn được cố định theo revision 406f09a45cc106a8f7b7fd0c25078883fe58cb1f.

## 1.2. Tiền xử lý và tạo cửa sổ ngữ cảnh

Đối với PhoBERT, văn bản tiếng Việt được tách từ bằng VnCoreNLP trước khi đưa qua bộ mã hóa BPE của PhoBERT. Đối với XLM-R, nhóm sử dụng bộ tách dưới từ gốc của mô hình và ánh xạ trực tiếp vị trí ký tự, không dùng bước tách từ bên ngoài. Hai quy trình đều giới hạn độ dài đầu vào ở 256 token và sử dụng cửa sổ trượt với doc_stride bằng 128 để xử lý các ngữ cảnh dài. Câu hỏi được giới hạn tối đa 64 token trong quy trình tiền xử lý.

Để tránh việc tạo đặc trưng đánh giá phụ thuộc vào đáp án chuẩn, cửa sổ và token của Dev/Test được xác định trước; thông tin Gold chỉ được sử dụng sau đó để gán nhãn vị trí nếu có đáp án. Các vị trí đầu-cuối của đáp án được ánh xạ về offset trong ngữ cảnh gốc. Báo cáo tiền xử lý ghi nhận 4.153 đặc trưng cho 3.814 câu hỏi ở PhoBERT và 4.954 đặc trưng ở XLM-R; không có câu hỏi nào bị bỏ qua.

## 1.3. Kiến trúc mô hình và huấn luyện

Hai mô hình sử dụng bộ mã hóa tiền huấn luyện PhoBERT-base và XLM-R-base. Trên biểu diễn ẩn của từng token, nhóm bổ sung một lớp tuyến tính tạo hai dãy điểm số tương ứng với vị trí bắt đầu và kết thúc của đáp án. Hàm mất mát là trung bình của hai thành phần cross-entropy cho vị trí bắt đầu và kết thúc; các đặc trưng không có nhãn hợp lệ được bỏ qua bằng chỉ số -100.

Cấu hình được chọn cho PhoBERT sử dụng learning rate 5×10⁻⁵, seed 12, ba epoch, batch size 8 và gradient accumulation bằng 2. XLM-R sử dụng cùng learning rate, seed, số epoch, batch size và hệ số tích lũy gradient. Bộ tối ưu AdamW được sử dụng cùng lịch learning rate có giai đoạn warm-up và suy giảm tuyến tính. PhoBERT được chọn theo kết quả F1 trên Dev trong nhóm cấu hình learning rate đã thử; XLM-R được huấn luyện bằng tokenizer dưới từ gốc để khắc phục vấn đề ranh giới từ của cấu hình trước.

Kết quả Dev của PhoBERT với seed 12 đạt EM 54,91% và F1 70,33%. Kiểm tra ba seed 12, 42 và 123 cho PhoBERT ghi nhận EM trung bình 55,43% (độ lệch chuẩn 0,56) và F1 trung bình 70,01% (độ lệch chuẩn 0,40). XLM-R native subword đạt EM 49,89% và F1 63,10% trên Dev.

## 1.4. Giải mã đáp án và xử lý câu không có đáp án

Ở mỗi cửa sổ, mô hình tạo các ứng viên bằng cách kết hợp vị trí bắt đầu và kết thúc có điểm số cao. Các cặp vị trí không hợp lệ, có vị trí kết thúc đứng trước vị trí bắt đầu hoặc vượt quá độ dài đáp án tối đa 30 token, bị loại bỏ. Nhóm giữ tối đa 20 ứng viên tốt nhất (n-best = 20), loại trùng theo vị trí ký tự và khôi phục chuỗi đáp án trực tiếp từ ngữ cảnh gốc thông qua offset.

Để xử lý câu hỏi không có đáp án, điểm chênh lệch giữa điểm null và điểm span tốt nhất được so sánh với một ngưỡng. Ngưỡng được lựa chọn trên Dev theo F1 và sau đó được giữ cố định khi đánh giá Public Test. Ngưỡng của PhoBERT là 0,2479505539; ngưỡng của XLM-R là 0,5627174377. Không điều chỉnh ngưỡng trên Public Test.

## 1.5. Chỉ số đánh giá và kiểm định

Exact Match (EM) đo tỷ lệ dự đoán trùng khớp hoàn toàn với một trong các đáp án chuẩn sau chuẩn hóa chữ thường, Unicode NFC, dấu câu và khoảng trắng. Token-level F1 đo độ chính xác và độ bao phủ theo token, sau đó lấy giá trị lớn nhất trong các đáp án tham chiếu. EM và F1 được tính trên toàn bộ tập đánh giá và báo cáo riêng cho câu có đáp án (HasAns) và không có đáp án (NoAns). Khoảng tin cậy 95% được tính bằng bootstrap 10.000 lần lấy mẫu theo câu hỏi. Ngoài ra, nhóm sử dụng bootstrap ghép cặp để ước lượng khoảng tin cậy cho chênh lệch PhoBERT trừ XLM-R.

# 2. Kết quả trên Public Test

Hai mô hình được đánh giá trên cùng 3.814 câu hỏi. Bảng 1 trình bày kết quả Dev và Public Test. Các giá trị trong cột khoảng tin cậy là khoảng tin cậy 95% của kết quả Public Test.

| Mô hình | Dev EM (%) | Dev F1 (%) | Test EM (%) | Test F1 (%) | Test EM: CI 95% | Test F1: CI 95% | HasAns F1 (%) | NoAns F1 (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PhoBERT-base | 54,91 | 70,33 | 61,04 | 72,01 | 59,49–62,56 | 70,69–73,32 | 76,00 | 62,88 |
| XLM-R-base | 49,89 | 63,10 | 52,86 | 63,09 | 51,26–54,46 | 61,66–64,56 | 66,91 | 54,35 |
| mBERT (B3) | — | — | — | — | — | — | — | — |

Trên Public Test, PhoBERT đạt EM 61,04% và F1 72,01%, cao hơn XLM-R với EM 52,86% và F1 63,09%. Chênh lệch giữa hai mô hình là 8,18 điểm phần trăm EM và 8,92 điểm phần trăm F1. Kết quả bootstrap ghép cặp 10.000 lần cho khoảng tin cậy 95% của chênh lệch EM là [6,50; 9,81] điểm phần trăm và của chênh lệch F1 là [7,44; 10,40] điểm phần trăm. Cả hai khoảng đều không chứa 0, cho thấy ưu thế của PhoBERT được duy trì trong phép so sánh ghép cặp trên tập này.

Khi xét riêng nhóm câu có đáp án, PhoBERT đạt F1 76,00%, cao hơn XLM-R 66,91%. Với nhóm câu không có đáp án, PhoBERT đạt 62,88%, trong khi XLM-R đạt 54,35%. Kết quả này cho thấy khoảng cách giữa hai mô hình không chỉ xuất hiện ở khả năng trích xuất span mà còn thể hiện ở quyết định từ chối khi ngữ cảnh không cung cấp đáp án.

PhoBERT có độ ổn định tương đối trên ba seed ở Dev, với độ lệch chuẩn F1 0,40 điểm phần trăm. Tuy nhiên, kết quả Public Test chính thức được báo cáo từ checkpoint seed 12 đã chọn; không lấy trung bình ba seed trên Test. Hàng mBERT (B3) được giữ trong bảng theo thiết kế nghiên cứu, nhưng chưa điền số liệu do gói bằng chứng hiện có không kèm số liệu gốc và trích dẫn tương ứng của bài báo.

# 3. Phân tích lỗi trên Public Test

## 3.1. Thiết kế mẫu rà soát

Để phân tích định tính, nhóm lấy mẫu 270 câu từ Public Test bằng seed 42 và phân tầng theo kết quả EM ghép cặp của hai mô hình: 120 câu cả hai mô hình sai, 80 câu chỉ XLM-R sai, 40 câu chỉ PhoBERT sai và 30 câu cả hai mô hình đúng làm nhóm đối chứng. Do đây là mẫu phân tầng không tỷ lệ, mỗi câu được gán trọng số thiết kế bằng quy mô tầng trong tổng thể chia cho số câu được lấy ở tầng đó. Tổng trọng số của 270 mẫu bằng 3.814, tương ứng kích thước Public Test.

Các kết luận ngữ nghĩa được tách khỏi EM/F1. EM/F1 phản ánh mức độ trùng khớp với đáp án chuẩn; việc rà soát nội dung còn xem xét câu hỏi, ngữ cảnh và dự đoán để phát hiện trường hợp Gold thiếu, sai hoặc câu hỏi chưa rõ. Vì vậy, một dự đoán có thể được ngữ cảnh hỗ trợ nhưng không trùng Gold nếu Gold có vấn đề; các trường hợp chưa đủ căn cứ được giữ riêng.

## 3.2. Kết quả rà soát và ước lượng có trọng số

| Đối tượng | Kết luận | Số mẫu / 270 | Ước lượng có trọng số (%) | CI 95% (%) |
| --- | --- | --- | --- | --- |
| PhoBERT | ĐÚNG | 180 | 77,12 | 73,03–80,60 |
| PhoBERT | SAI | 78 | 18,73 | 16,27–21,27 |
| PhoBERT | CẦN ĐỐI CHIẾU | 12 | 4,15 | 1,68–7,59 |
| XLM-R | ĐÚNG | 148 | 69,71 | 65,61–73,30 |
| XLM-R | SAI | 104 | 24,81 | 22,21–27,42 |
| XLM-R | CẦN ĐỐI CHIẾU | 18 | 5,48 | 2,79–9,15 |
| Gold | HỢP LỆ | 218 | 86,27 | 82,38–89,46 |
| Gold | CẦN SỬA | 40 | 9,66 | 7,46–11,87 |
| Gold | CHƯA CHẮC | 12 | 4,07 | 1,63–7,47 |

Theo kết quả rà soát trên mẫu, PhoBERT có 180/270 trường hợp được đánh giá đúng, trong khi XLM-R có 148/270. Sau khi áp dụng trọng số thiết kế, tỷ lệ ước lượng tương ứng là 77,12% và 69,71%. Đây là kết quả đánh giá nội dung trên mẫu rà soát có trọng số, không thay thế EM/F1 chính thức tính trên toàn bộ 3.814 câu.

Đối với đáp án chuẩn, 218/270 trường hợp được đánh giá phù hợp, 40 trường hợp cần sửa và 12 trường hợp chưa đủ căn cứ để kết luận. Các mẫu Gold cần sửa hoặc chưa chắc được tách khỏi mẫu số khi phân tích nguyên nhân lỗi của mô hình, nhằm tránh quy lỗi cho mô hình trong trường hợp chính câu hỏi hoặc đáp án chuẩn có vấn đề.

## 3.3. Các nhóm lỗi thường gặp

Bảng 3 chỉ xét các trường hợp được đánh giá sai trong khi Gold được xác định là hợp lệ: 65 trường hợp của PhoBERT và 92 trường hợp của XLM-R. Tỷ trọng trong bảng được tính có trọng số trong tổng nhóm lỗi đủ điều kiện của từng mô hình; khoảng tin cậy được ước lượng bằng bootstrap phân tầng theo 13 tầng kết hợp giữa nhóm kết quả ghép cặp và nhóm lấy mẫu.

| Mô hình | Nhóm lỗi | Số mẫu | Tỷ trọng có trọng số (%) | CI 95% (%) |
| --- | --- | --- | --- | --- |
| PhoBERT | Từ chối dù ngữ cảnh có câu trả lời | 33 | 50,10 | 43,61–58,24 |
| PhoBERT | Sai sự kiện hoặc ngữ nghĩa | 20 | 31,10 | 22,35–38,94 |
| PhoBERT | Sai thực thể hoặc quan hệ | 8 | 12,53 | 5,13–19,78 |
| PhoBERT | Câu trả lời thiếu ý | 2 | 3,14 | 0,00–7,76 |
| PhoBERT | Sai chủ thể hoặc đối tượng | 2 | 3,12 | 0,00–7,78 |
| XLM-R | Từ chối dù ngữ cảnh có câu trả lời | 53 | 57,69 | 51,57–64,66 |
| XLM-R | Sai sự kiện hoặc ngữ nghĩa | 24 | 26,15 | 19,06–32,98 |
| XLM-R | Sai thực thể hoặc quan hệ | 6 | 6,60 | 2,22–11,63 |
| XLM-R | Sai chủ thể hoặc đối tượng | 5 | 5,35 | 1,11–10,17 |
| XLM-R | Bất đồng về khả năng trả lời theo ngữ cảnh | 3 | 3,15 | 0,00–6,77 |
| XLM-R | Tiền đề câu hỏi không khớp ngữ cảnh | 1 | 1,05 | 0,00–3,32 |

Ở cả hai mô hình, nhóm lỗi nổi bật nhất là từ chối dù ngữ cảnh có câu trả lời. Nhóm này chiếm 50,10% lỗi đủ điều kiện của PhoBERT và 57,69% của XLM-R. Điều đó cho thấy việc xác định đúng khả năng trả lời vẫn là một thách thức đáng kể, đặc biệt với các câu hỏi có đáp án được diễn đạt gián tiếp hoặc nằm trong đoạn văn dài.

Nhóm sai sự kiện hoặc ngữ nghĩa đứng thứ hai, chiếm 31,10% ở PhoBERT và 26,15% ở XLM-R. Các trường hợp này thường liên quan đến việc chọn đúng chủ đề chung nhưng nhầm quan hệ, sự kiện hoặc ý nghĩa mà câu hỏi yêu cầu. Nhóm sai thực thể hoặc quan hệ chiếm tỷ trọng nhỏ hơn, nhưng vẫn cho thấy mô hình có thể trích xuất một thực thể xuất hiện trong ngữ cảnh mà không bảo đảm thực thể đó trả lời đúng quan hệ được hỏi.

Số trường hợp được phân loại là câu trả lời thiếu ý hoặc sai chủ thể tương đối nhỏ. Do đó, chưa nên kết luận đây là nhóm lỗi chi phối. Các trường hợp câu hỏi có tiền đề chưa rõ hoặc có bất đồng về khả năng trả lời được giữ thành nhóm riêng, không gộp vào lỗi trích xuất thông thường.

## 3.4. Ví dụ định tính

Ví dụ 1 – Từ chối khi ngữ cảnh có đáp án (Question ID: 0001-0013-0005). Câu hỏi yêu cầu căn cứ cho thấy con người đã sinh sống ở khu vực sông Seine khoảng 40.000 năm trước. Đáp án chuẩn nêu các công cụ đá được tìm thấy ở bờ sông Seine, nhưng PhoBERT không đưa ra đoạn trả lời. Trường hợp này minh họa lỗi từ chối dù ngữ cảnh có thông tin phù hợp.

Ví dụ 2 – Nhầm thông tin thống kê với ý nghĩa được hỏi (Question ID: 0004-0049-0005). Câu hỏi yêu cầu nêu ưu điểm của vũ khí dẫn đường thông minh của Hoa Kỳ. Đáp án chuẩn đề cập khả năng giảm thiểu tổn thất dân sự, trong khi PhoBERT trả về tỷ lệ vũ khí dẫn đường chính xác trong tổng số bom của liên quân. Dự đoán có liên quan đến cùng chủ đề nhưng không trả lời quan hệ lợi ích được hỏi.

Ví dụ 3 – Nhầm thực thể địa lý (Question ID: 0001-0010-0003). Câu hỏi hỏi địa điểm nằm trên tuyến kênh Saint-Martin nối bồn Villette với thượng lưu sông Seine. XLM-R trả lời Saint-Denis, trong khi ngữ cảnh và đáp án chuẩn chỉ ra phố Faubourg-du-Temple ở quảng trường Bastille. Đây là trường hợp chọn nhầm một địa danh cùng xuất hiện trong ngữ cảnh.

Ví dụ 4 – Nhầm loại thông tin (Question ID: 0002-0012-0004). Câu hỏi hỏi nhiệt độ của Nouvelle-Calédonie năm 2014, nhưng ngữ cảnh chỉ cung cấp dân số. XLM-R trả lời 268.767, tức một giá trị dân số chứ không phải nhiệt độ. Việc giữ nguyên câu hỏi không có đáp án và từ chối trả lời sẽ phù hợp hơn.

## 3.5. Đối chiếu kết quả giữa hai lượt đánh giá

| Tiêu chí | Số câu có kết quả đối chiếu hoàn tất | Số câu trùng nhãn | Tỷ lệ trùng nhãn (%) | Kappa |
| --- | --- | --- | --- | --- |
| Đánh giá PhoBERT | 70 | 63 | 90,0 | 0,780 |
| Đánh giá XLM-R | 70 | 58 | 82,9 | 0,669 |
| Tính hợp lệ của Gold | 70 | 56 | 80,0 | 0,032 |

Trong 81 câu được chọn để đối chiếu, hiện có 70 câu có đủ kết quả ở cả hai lượt đánh giá; 11 câu còn thiếu kết quả hoàn tất nên không đưa vào phép tính Kappa. Tỷ lệ trùng nhãn đạt 90,0% đối với PhoBERT, 82,9% đối với XLM-R và 80,0% đối với tính hợp lệ của Gold. Kappa lần lượt là 0,780; 0,669 và 0,032. Riêng Kappa của Gold thấp dù tỷ lệ trùng nhãn đạt 80%, vì vậy cần đọc đồng thời với phân bố nhãn và bảng bất đồng, không diễn giải riêng một chỉ số.

Ngoài 70 câu đã đối chiếu, 189 câu còn lại trong mẫu 270 chưa có lượt đối chiếu thứ hai. Do đó, các kết quả trên 270 câu phản ánh bộ rà soát hiện có; không được mô tả là toàn bộ 270 câu đã được hai lượt đánh giá độc lập.

# 4. Kết luận

Kết quả trên Public Test UIT-ViQuAD 2.0 cho thấy PhoBERT-base đạt hiệu quả cao hơn XLM-R-base trong thiết lập thí nghiệm này. PhoBERT đạt EM 61,04% và F1 72,01%, so với 52,86% và 63,09% của XLM-R. Chênh lệch ghép cặp có khoảng tin cậy 95% không chứa 0 ở cả EM và F1, củng cố nhận định rằng PhoBERT có ưu thế trên tập đánh giá được sử dụng.

Phân tích mẫu 270 câu cho thấy lỗi từ chối dù ngữ cảnh có câu trả lời và lỗi sai sự kiện/ngữ nghĩa là hai nhóm đáng chú ý. XLM-R có tỷ trọng từ chối sai cao hơn trong nhóm lỗi đủ điều kiện, trong khi cả hai mô hình đều gặp khó khăn khi câu hỏi yêu cầu xác định đúng quan hệ giữa thực thể, sự kiện và thông tin trong đoạn văn. Kết quả rà soát Gold cũng cho thấy một phần câu hỏi hoặc đáp án chuẩn cần được chỉnh sửa, vì vậy đánh giá mô hình cần tách biệt lỗi dự đoán với vấn đề của dữ liệu.

Kết luận này có một số giới hạn. Thứ nhất, kết quả Public Test sử dụng một checkpoint cuối cho mỗi mô hình; kiểm tra nhiều seed chỉ được báo cáo trên Dev đối với PhoBERT. Thứ hai, hai mô hình sử dụng quy trình token hóa khác nhau: PhoBERT có tách từ VnCoreNLP, còn XLM-R dùng tokenizer dưới từ gốc. Vì vậy, chênh lệch quan sát được phản ánh toàn bộ pipeline chứ không chỉ riêng kiến trúc bộ mã hóa. Thứ ba, mẫu rà soát 270 câu là mẫu phân tầng, cần sử dụng trọng số thiết kế khi suy rộng; 11 câu chưa hoàn tất đối chiếu và 189 câu chưa có lượt đối chiếu thứ hai. Cuối cùng, kết quả trên UIT-ViQuAD 2.0 chưa đủ để khẳng định hiệu quả tương tự trên các miền tài liệu chuyên ngành khác.

# 5. Related Work – bản nháp

Các nghiên cứu về hỏi đáp trích xuất thường mô hình hóa nhiệm vụ như việc xác định một đoạn văn bản liên tục trong ngữ cảnh để làm câu trả lời. Cách tiếp cận này giúp đầu ra có thể truy nguyên trực tiếp về nguồn, đồng thời đặt ra yêu cầu mô hình phải xác định được trường hợp ngữ cảnh không chứa đáp án. Thiết lập có cả câu hỏi có đáp án và không có đáp án vì vậy là cơ sở phù hợp để đánh giá đồng thời khả năng trích xuất span và khả năng từ chối.

Đối với tiếng Việt, PhoBERT cung cấp bộ biểu diễn tiền huấn luyện chuyên biệt cho ngôn ngữ, trong khi XLM-R cung cấp một lựa chọn đa ngôn ngữ có khả năng chuyển giao giữa nhiều ngôn ngữ. Việc đặt hai mô hình trong cùng bài toán cho phép so sánh một bộ mã hóa chuyên biệt tiếng Việt với một bộ mã hóa đa ngôn ngữ. Tuy nhiên, trong thí nghiệm hiện tại, quy trình tiền xử lý cũng khác nhau: PhoBERT sử dụng tách từ VnCoreNLP và BPE, còn XLM-R dùng trực tiếp tokenizer dưới từ. Do đó, kết quả nên được diễn giải như so sánh hai pipeline triển khai thay vì phép kiểm soát chỉ thay đổi backbone.

UIT-ViQuAD 2.0 cung cấp dữ liệu hỏi đáp tiếng Việt với các câu hỏi có và không có đáp án, tạo điều kiện đánh giá khả năng trích xuất và quyết định từ chối trong cùng một bộ chuẩn. Khác với phương pháp sinh câu trả lời tự do, mô hình trích xuất bị giới hạn bởi nội dung của đoạn văn được cung cấp, giúp tăng khả năng truy nguyên nguồn. Đổi lại, mô hình khó tổng hợp thông tin nằm rải rác ở nhiều đoạn hoặc diễn đạt câu trả lời khi nội dung không xuất hiện thành một span rõ ràng.

Lưu ý biên tập: gói nguồn hiện có không kèm tệp ghi chú đọc hoặc danh mục tài liệu tham khảo của nhóm. Vì yêu cầu của kế hoạch là chỉ trích dẫn tài liệu nhóm đã đọc, phần này chưa tự thêm tên tác giả, năm xuất bản hoặc mục tài liệu tham khảo. Cần ghép trích dẫn từ danh mục đọc thực tế trước khi nộp.

# 6. Các điểm cần hoàn tất trước khi ghép báo cáo nhóm

| Hạng mục | Việc cần làm |
| --- | --- |
| Bảng 1 – B3 mBERT | Bổ sung EM/F1 và trích dẫn chính xác từ bài báo gốc; hiện chưa có số liệu nguồn trong gói bằng chứng. |
| Related Work | Đối chiếu các đoạn tổng quan với ghi chú đọc và danh mục tài liệu tham khảo của nhóm. |
| Phiếu đối chiếu 81 câu | Hoàn tất 11 câu còn thiếu kết quả; Kappa hiện chỉ tính trên 70 câu. |
| Mẫu 270 câu | Ghi rõ 189 câu chưa có lượt đối chiếu thứ hai; không trình bày như toàn bộ mẫu đã được hai lượt chấm. |
| Ghép báo cáo ACL | B và C cần cung cấp phần Retrieval, RAG, bảng hệ thống và ablation để hoàn thiện bản thảo chung. |

# Nguồn dữ liệu và bằng chứng

Các số liệu thực nghiệm trong bản nháp được lấy từ A_WEEK5_FINAL_TEST_EVIDENCE: results/table1_public_test.csv, results/phobert_summary.json, results/xlmr_summary.json và results/paired_bootstrap_phobert_minus_xlmr.json. Thiết lập và mã xử lý được đối chiếu với A_WEEK5_SOURCE, gồm src/preprocessing_qa.py, src/train_qa.py, src/qa_nbest.py, src/qa_metrics.py và scripts/eval_qa_nbest.py. Phân tích lỗi lấy từ A_HOA_270_RASOAT_LAN_CUOI.xlsx; phép tính Kappa lấy từ sheet Kappa và đối chiếu 81 câu lấy từ sheet Doi_chieu_81.
