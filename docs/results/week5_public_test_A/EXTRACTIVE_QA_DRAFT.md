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

| Mô hình | Tokenizer / tách từ | Dev EM (%) | Dev F1 (%) | Test EM (%) | Test F1 (%) | Test EM: CI 95% | Test F1: CI 95% | HasAns F1 (%) | NoAns F1 (%) |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| PhoBERT-base | VnCoreNLP + BPE | 54,91 | 70,33 | 61,04 | 72,01 | 59,49–62,56 | 70,69–73,32 | 76,00 | 62,88 |
| XLM-R-base | Native subword tokenizer | 49,89 | 63,10 | 52,86 | 63,09 | 51,26–54,46 | 61,66–64,56 | 66,91 | 54,35 |
| mBERT (B3) | Subword tokenizer; bài gốc không mô tả bước tách từ tiếng Việt riêng | — | — | 53,55* | 63,03* | — | — | — | — |

Trên Public Test, PhoBERT đạt EM 61,04% và F1 72,01%, cao hơn XLM-R với EM 52,86% và F1 63,09%. Chênh lệch giữa hai mô hình là 8,18 điểm phần trăm EM và 8,92 điểm phần trăm F1. Kết quả bootstrap ghép cặp 10.000 lần cho khoảng tin cậy 95% của chênh lệch EM là [6,50; 9,81] điểm phần trăm và của chênh lệch F1 là [7,44; 10,40] điểm phần trăm. Cả hai khoảng đều không chứa 0, cho thấy ưu thế của PhoBERT được duy trì trong phép so sánh ghép cặp trên tập này.

Khi xét riêng nhóm câu có đáp án, PhoBERT đạt F1 76,00%, cao hơn XLM-R 66,91%. Với nhóm câu không có đáp án, PhoBERT đạt 62,88%, trong khi XLM-R đạt 54,35%. Kết quả này cho thấy khoảng cách giữa hai mô hình không chỉ xuất hiện ở khả năng trích xuất span mà còn thể hiện ở quyết định từ chối khi ngữ cảnh không cung cấp đáp án.

PhoBERT có độ ổn định tương đối trên ba seed ở Dev, với độ lệch chuẩn F1 0,40 điểm phần trăm. Tuy nhiên, kết quả Public Test chính thức được báo cáo từ checkpoint seed 12 đã chọn; không lấy trung bình ba seed trên Test. Dòng mBERT (B3) ghi lại kết quả được nêu trong proposal của nhóm (EM 53,55%, F1 63,03%; \citep{nguyen2022vimrc}). Đây là kết quả tham chiếu từ nghiên cứu trước, không phải lần chạy lại trên đúng revision và 3.814 câu của thí nghiệm hiện tại; do đó không có CI hoặc chỉ số HasAns/NoAns tương ứng và không nên diễn giải như phép so sánh hoàn toàn đồng điều kiện. *Số liệu B3 được trích từ nguồn tham chiếu, không phải kết quả thực nghiệm mới của nhóm.

Theo số B3 ghi trong proposal, F1 của PhoBERT cao hơn 8,98 điểm phần trăm (72,01% so với 63,03%), đạt chiều so sánh mô tả của KPI (i). Chưa phải phép xác nhận cùng điều kiện; cần đối chiếu bài gốc và khác biệt snapshot trước khi chốt KPI.

### Ablation PhoBERT không tách từ trên Dev

Cấu hình PhoBERT không sử dụng bước tách từ đạt EM 36,13% và F1 43,81% trên tập Dev (2.768 câu), sau khi chọn ngưỡng trên Dev. Kết quả này thấp hơn cấu hình PhoBERT chính (EM 54,91%, F1 70,33%). Tuy nhiên, đây không phải phép ablation chỉ thay đổi riêng bước tách từ: cấu hình không tách từ giải mã theo ranh giới từ và offset ký tự, trong khi pipeline chính dùng VnCoreNLP kết hợp BPE. Vì vậy, chênh lệch phản ánh khác biệt của toàn bộ pipeline tiền xử lý và giải mã; không quy riêng mức giảm cho bước tách từ.

# 3. Phân tích lỗi trên Public Test

## 3.1. Thiết kế mẫu rà soát

Để phân tích định tính, nhóm lấy mẫu 270 câu từ Public Test bằng seed 42 và phân tầng theo kết quả EM ghép cặp của hai mô hình: 120 câu cả hai mô hình sai, 80 câu chỉ XLM-R sai, 40 câu chỉ PhoBERT sai và 30 câu cả hai mô hình đúng làm nhóm đối chứng. Do đây là mẫu phân tầng không tỷ lệ, mỗi câu được gán trọng số thiết kế bằng quy mô tầng trong tổng thể chia cho số câu được lấy ở tầng đó. Tổng trọng số của 270 mẫu bằng 3.814, tương ứng kích thước Public Test.

Các kết luận ngữ nghĩa được tách khỏi EM/F1. EM/F1 phản ánh mức độ trùng khớp với đáp án chuẩn; việc rà soát nội dung còn xem xét câu hỏi, ngữ cảnh và dự đoán để phát hiện trường hợp Gold thiếu, sai hoặc câu hỏi chưa rõ. Vì vậy, một dự đoán có thể được ngữ cảnh hỗ trợ nhưng không trùng Gold nếu Gold có vấn đề; các trường hợp chưa đủ căn cứ được giữ riêng.

## 3.2. Kết quả rà soát và ước lượng có trọng số

Các bảng sử dụng bản rà soát bổ sung v1 từ nguồn 30 cột. So với nguồn này, 12 trường nhãn/taxonomy của 8 ID được điều chỉnh có lý do; chưa có xác nhận của nhóm. Nhãn A/C và điểm EM/F1 gốc không đổi. Tỷ lệ được ước lượng bằng trọng số thiết kế; CI 95% dùng bootstrap có hoàn lại trong 13 tầng, 10.000 lần, seed 42, không hiệu chỉnh tổng thể hữu hạn.

| Đối tượng | Kết luận | Số mẫu / 270 | Ước lượng có trọng số (%) | CI 95% (%) |
| --- | --- | --- | --- | --- |
| PhoBERT | ĐÚNG | 189 | 79,18 | 75,25–82,59 |
| PhoBERT | SAI | 74 | 17,89 | 15,46–20,36 |
| PhoBERT | CẦN ĐỐI CHIẾU | 7 | 2,93 | 0,73–6,34 |
| XLM-R | ĐÚNG | 148 | 69,80 | 65,79–73,32 |
| XLM-R | SAI | 104 | 24,69 | 22,11–27,31 |
| XLM-R | CẦN ĐỐI CHIẾU | 18 | 5,51 | 2,82–9,16 |
| Gold | HỢP LỆ | 217 | 86,03 | 81,97–89,42 |
| Gold | CẦN SỬA | 47 | 11,32 | 8,89–13,78 |
| Gold | CHƯA CHẮC | 6 | 2,65 | 0,47–5,86 |

Tỷ lệ ĐÚNG có trọng số là 79,18% với PhoBERT và 69,80% với XLM-R. Đây là ước lượng trên mẫu rà soát, không thay thế EM/F1 chính thức. Gold gồm 217 HỢP LỆ, 47 CẦN SỬA và 6 CHƯA CHẮC; các trường hợp Gold không hợp lệ hoặc chưa chắc không tham gia mẫu số phân tích nguyên nhân lỗi.

## 3.3. Các nhóm lỗi thường gặp

Chỉ xét trường hợp mô hình SAI và Gold HỢP LỆ (PhoBERT n=66, XLM-R n=94). False Answer: NoAns với dự đoán không rỗng. False Refusal: HasAns với dự đoán rỗng. Các nhóm còn lại phân theo sai biên span hoặc sai thực thể/quan hệ/sự kiện/ngữ nghĩa. CI 95% dùng bootstrap phân tầng như mục 3.2.

| Mô hình | Nhóm lỗi | Số mẫu | Tỷ trọng có trọng số (%) | CI 95% (%) |
| --- | --- | --- | --- | --- |
| PhoBERT | Trả lời khi không có đáp án (False Answer) | 19 | 29,22 | 21,05–36,82 |
| PhoBERT | Từ chối dù có đáp án (False Refusal) | 32 | 47,72 | 41,22–55,97 |
| PhoBERT | Sai biên span | 1 | 1,55 | 0,00–5,02 |
| PhoBERT | Sai thực thể/quan hệ/sự kiện/ngữ nghĩa | 14 | 21,51 | 12,91–29,66 |
| XLM-R | Trả lời khi không có đáp án (False Answer) | 26 | 27,51 | 21,13–33,54 |
| XLM-R | Từ chối dù có đáp án (False Refusal) | 52 | 55,36 | 49,40–62,08 |
| XLM-R | Sai biên span | 2 | 2,07 | 0,00–5,13 |
| XLM-R | Sai thực thể/quan hệ/sự kiện/ngữ nghĩa | 14 | 15,06 | 8,85–21,14 |

Hai lỗi liên quan khả năng trả lời cộng lại chiếm PhoBERT 76,95% (CI 95%: 68,90–85,45%) và XLM-R 82,87% (CI 95%: 76,67–89,25%). Đây là tỷ trọng trong lỗi đủ điều kiện của từng mô hình, không phải tỷ lệ lỗi trên toàn bộ tập Test. Không có phép đo riêng độ dài ngữ cảnh hoặc độ gián tiếp của đáp án; không kết luận hai yếu tố này gây lỗi.

## 3.4. Đối chiếu taxonomy giữa Dev và Public Test

14 nhãn Dev ánh xạ về ba nhóm rộng; hai nhãn hỗn hợp phân tách theo `error_type` và `analysis_note`. Việc gán nhãn Dev có hỗ trợ bằng mô hình và chưa được xác nhận độc lập. Mẫu Dev 66 lỗi được lấy theo thiết kế khác với Test, nên đối chiếu chỉ mang tính mô tả.

| Nhóm lỗi rộng | Dev n | Dev (%) | PhoBERT Test n | PhoBERT Test (%) có trọng số | XLM-R Test n | XLM-R Test (%) có trọng số |
| --- | --- | --- | --- | --- | --- | --- |
| Sai biên span | 14 | 21,21 | 1 | 1,55 | 2 | 2,07 |
| Khả năng trả lời / answerability | 34 | 51,52 | 51 | 76,95 | 78 | 82,87 |
| Sai số liệu/thực thể hoặc ngữ nghĩa | 18 | 27,27 | 14 | 21,51 | 14 | 15,06 |

Test dùng tỷ trọng có trọng số trên lỗi đủ điều kiện (66/94); Dev dùng tỷ lệ đếm trên 66 lỗi. Không diễn giải chênh lệch là kết quả kiểm định trực tiếp.

## 3.5. Ví dụ định tính

Ví dụ đúng: các ID `0001-0023-0004`, `0002-0015-0005`, `0004-0011-0004` và `0017-0034-0001` đều có EM=1 ở cả hai mô hình, nhãn rà soát ĐÚNG và Gold HỢP LỆ trong phiên bản này. Có thể nối ID với revision bộ dữ liệu đã ghim để đối chiếu nội dung.

Ví dụ sai: tại `0001-0010-0003` cả hai mô hình nhầm địa danh và cùng trả lời Saint-Denis (lượt C còn chờ); tại `0015-0036-0002` XLM-R lặp lại danh hiệu thay vì giải thích nghĩa, nên nhãn đề xuất được điều chỉnh thành SAI. Ví dụ `0002-0018-0005` cho thấy bỏ cụm hạn định có thể làm thay đổi nghĩa; Gold cũng chứa một phương án không phù hợp, nên trường hợp này không được tính vào nhóm lỗi đủ điều kiện.

![So sánh EM và F1 trên Public Test](figures/public_test_em_f1.png)

## 3.6. Đối chiếu kết quả giữa hai lượt đánh giá

Mẫu đối chiếu lượt hai gồm 81 câu, được chọn bằng cách lấy 30% trong từng nhóm kết quả EM ghép cặp: 36/120 câu cả hai mô hình sai, 24/80 câu chỉ XLM-R sai, 12/40 câu chỉ PhoBERT sai và 9/30 câu cả hai mô hình đúng. Người rà soát lượt hai được ghi trong workbook là C. Trong 81 câu được chọn, 70 câu có phiếu C hoàn tất và 11 câu vẫn ở trạng thái CẦN HỘI Ý.

| Tiêu chí | Số câu hoàn tất | Trùng nhãn A–C | Tỷ lệ trùng (%) | Cohen's κ |
| --- | ---: | ---: | ---: | ---: |
| PhoBERT | 70 | 63 | 90,0 | 0,780 |
| XLM-R | 70 | 58 | 82,9 | 0,669 |
| Gold | 70 | 56 | 80,0 | 0,032 |

Kappa được tính từ nhãn A và C trước khi chốt kết luận cuối, chỉ trên 70 câu có đủ hai lượt. Bảng 3.2 và 3.3 sử dụng kết luận cuối, nên hai loại số liệu không cùng thời điểm gán nhãn. Trong các phiếu hoàn tất, có ba thay đổi kết luận theo mô hình ở hai Question ID: PhoBERT tại `0017-0027-0002` chuyển từ ĐÚNG ở cả A và C sang SAI vì dự đoán từ chối dù ngữ cảnh có câu trả lời; PhoBERT và XLM-R tại `0012-0028-0008` chuyển từ ĐÚNG ở cả A và C sang CẦN ĐỐI CHIẾU do chủ thể trong câu hỏi (“ban chấp hành nước Anh”) không khớp chủ thể trong ngữ cảnh (ban chấp hành Quốc hội Ấn Độ). Hồ sơ hiện có không định danh người đưa ra kết luận cuối.

Ngoài 70 câu hoàn tất, có 11 câu trong mẫu chưa có lượt C hoàn tất và 189 câu nằm ngoài mẫu đối chiếu. Tổng cộng 200/270 câu chưa có kết quả đối chiếu thứ hai hoàn tất. Kappa chỉ phản ánh 70 câu đã hoàn tất, không đại diện cho toàn bộ 270 câu.

## 3.7. Chất lượng bằng chứng kiểm tra Gold

Nguồn 30 cột có 189/270 ô bằng chứng Gold dùng câu mẫu; sau điều chỉnh nhãn, các ID này gồm 175 HỢP LỆ, 11 CẦN SỬA và 3 CHƯA CHẮC. Bản bổ sung ghi lý do cụ thể cho 7 thay đổi Gold và kiểm tra vị trí xuất hiện của các phương án tham chiếu trong ngữ cảnh chuẩn hóa cho toàn bộ 189 ID. Kết quả kiểm tra vị trí chỉ chứng minh sự xuất hiện của chuỗi, không xác nhận đúng nghĩa hoặc khả năng trả lời. Không tự động công nhận Gold chỉ vì có chuỗi khớp.

Còn 164 lượt EM=0 được gắn ĐÚNG (82 mỗi mô hình; 125 ID duy nhất) cần hoàn tất đối chiếu ngữ nghĩa. Kết quả kiểm tra chuỗi và các thay đổi nhãn được lưu riêng, chưa phải xác nhận độc lập của A/C.

# 4. Kết luận

PhoBERT đạt EM/F1 61,04/72,01% trên Public Test, cao hơn XLM-R (52,86/63,09%). Khoảng tin cậy ghép cặp của chênh lệch EM và F1 không chứa 0. Kết quả phản ánh hai pipeline hoàn chỉnh, không chỉ khác biệt kiến trúc encoder.

Bản rà soát bổ sung v1 cho thấy False Answer và False Refusal chiếm tỷ trọng lớn trong lỗi đủ điều kiện: PhoBERT 76,95% (CI 95%: 68,90–85,45%) và XLM-R 82,87% (CI 95%: 76,67–89,25%). Chất lượng Gold còn hạn chế (47 CẦN SỬA, 6 CHƯA CHẮC), vì vậy cần phân biệt lỗi dữ liệu với lỗi mô hình. Kết luận định tính còn chờ xác nhận bản nhãn; chỉ 70/81 phiếu C hoàn tất, 11 phiếu chờ, 189 ngoài mẫu. Các số liệu chính thức EM/F1 không bị thay đổi bởi bản rà soát này. Kết quả chưa đủ để suy rộng sang các miền tài liệu khác.

# 5. Related Work – bản nháp

Các nghiên cứu về hỏi đáp trích xuất thường mô hình hóa nhiệm vụ như việc xác định một đoạn văn bản liên tục trong ngữ cảnh để làm câu trả lời, như trong thiết lập SQuAD 2.0 có cả câu hỏi không thể trả lời \citep{rajpurkar-etal-2018-know}. Cách tiếp cận này giúp đầu ra có thể truy nguyên trực tiếp về nguồn, đồng thời đặt ra yêu cầu mô hình phải xác định được trường hợp ngữ cảnh không chứa đáp án. Thiết lập có cả câu hỏi có đáp án và không có đáp án vì vậy là cơ sở phù hợp để đánh giá đồng thời khả năng trích xuất span và khả năng từ chối.

Đối với tiếng Việt, PhoBERT cung cấp bộ biểu diễn tiền huấn luyện chuyên biệt cho ngôn ngữ \citep{nguyen-tuan-nguyen-2020-phobert}, trong khi XLM-R cung cấp một lựa chọn đa ngôn ngữ có khả năng chuyển giao giữa nhiều ngôn ngữ \citep{conneau-etal-2020-unsupervised}. Việc đặt hai mô hình trong cùng bài toán cho phép so sánh một bộ mã hóa chuyên biệt tiếng Việt với một bộ mã hóa đa ngôn ngữ. Tuy nhiên, trong thí nghiệm hiện tại, quy trình tiền xử lý cũng khác nhau: PhoBERT sử dụng tách từ VnCoreNLP và BPE, còn XLM-R dùng trực tiếp tokenizer dưới từ. Do đó, kết quả nên được diễn giải như so sánh hai pipeline triển khai thay vì phép kiểm soát chỉ thay đổi backbone.

UIT-ViQuAD cung cấp dữ liệu hỏi đáp tiếng Việt và là nền tảng cho các thiết lập đánh giá có đáp án và không có đáp án \citep{nguyen-etal-2020-vietnamese,nguyen2022vimrc}. Khác với phương pháp sinh câu trả lời tự do, mô hình trích xuất bị giới hạn bởi nội dung của đoạn văn được cung cấp, giúp tăng khả năng truy nguyên nguồn. Đổi lại, mô hình khó tổng hợp thông tin nằm rải rác ở nhiều đoạn hoặc diễn đạt câu trả lời khi nội dung không xuất hiện thành một span rõ ràng.
