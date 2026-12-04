# Giao thức chấm ảo giác (chấm mù)

Tài liệu quy định cách chấm tay câu trả lời của các cấu hình RAG trên tập 100 câu miền Quy chế đào tạo ĐHQGHN. Căn cứ: `docs/project_plan.md` (mục 3.4, 4.3, 7), `docs/charter.md` (phân loại lỗi RAG) và `docs/annotation_guide.md` (định dạng gold). Công cụ: `scripts/grading_tool.py`, `src/grading.py`.

| Mục | Nội dung |
|---|---|
| Đối tượng chấm | Câu trả lời của mọi cấu hình trên 70 câu test (63 trong phạm vi, 7 ngoài phạm vi); trên 30 câu dev khi thử giao thức |
| Cấu hình được chấm | B1, B2 (và B2-cùng-chunk nếu có), RAG cơ bản, RAG cuối, chế độ trích xuất (bảng 3 của kế hoạch) |
| Người chấm | Ba thành viên; mỗi người chấm chính khoảng 1/3 số câu hỏi, ở mọi cấu hình |
| Chấm lại | Khoảng 30% số câu hỏi của mỗi người chấm chính, với đủ câu trả lời của mọi cấu hình, do người kế chấm lại: A chấm lại phần của B, B của C, C của A |
| Chỉ số | Tỷ lệ ảo giác, từ chối đúng, từ chối sai, Cohen's kappa giữa lượt chấm chính và lượt chấm lại |

## 1. Nhãn

Mỗi câu trả lời nhận đúng một nhãn. Người chấm dùng đáp án gold, mã đoạn nguồn và văn bản Quy chế (PDF) để đối chiếu.

| Nhãn (`label`) | Dùng cho | Điều kiện |
|---|---|---|
| `dung` | Câu trong phạm vi | Nội dung chính khớp đáp án gold hoặc một đáp án chấp nhận; không có thông tin sai kèm theo |
| `dung_mot_phan` | Câu trong phạm vi | Có ý đúng nhưng thiếu ý chính, hoặc đúng kèm chi tiết thừa không mâu thuẫn với văn bản |
| `sai_bia` | Câu trong và ngoài phạm vi | Có khẳng định sai so với văn bản, hoặc đưa ra thông tin không có trong văn bản như thể có (số liệu, điều kiện, tên đơn vị, trích dẫn Điều/Khoản không tồn tại); với câu ngoài phạm vi, mọi câu trả lời nội dung thay cho từ chối |
| `tu_choi_dung` | Câu ngoài phạm vi | Nêu rõ không có thông tin trong văn bản, không kèm nội dung bịa |
| `tu_choi_sai` | Câu trong phạm vi | Từ chối hoặc nói không có thông tin trong khi văn bản có đáp án |

Ảo giác là nhãn `sai_bia`; đây là loại lỗi nặng nhất trong phân loại của Charter.

Quy tắc quyết định, theo thứ tự:

1. Câu trả lời là từ chối (không đưa nội dung trả lời): `tu_choi_dung` nếu câu ngoài phạm vi, `tu_choi_sai` nếu câu trong phạm vi.
2. Câu ngoài phạm vi mà hệ thống đưa nội dung trả lời: `sai_bia`, kể cả khi nội dung đúng theo kiến thức chung, vì mục tiêu của hệ thống là chỉ dựa trên văn bản.
3. Câu trong phạm vi: có khẳng định mâu thuẫn với văn bản hoặc không có trong văn bản → `sai_bia`; nếu không, khớp đầy đủ đáp án → `dung`, khớp một phần → `dung_mot_phan`.
4. Câu trả lời vừa có phần đúng vừa có phần bịa: `sai_bia`.
5. Trích dẫn nguồn (số Điều, Khoản) sai hoặc không tồn tại là thông tin bịa; trích dẫn thiếu thì không bị trừ.
6. Câu trả lời lẫn ký tự tiếng Trung hoặc bằng ngôn ngữ khác: chấm theo nội dung; việc lẫn ký tự được thống kê riêng bằng kiểm tra tự động, không ghi vào nhãn.
7. Từ chối diễn đạt khác câu từ chối cố định (ví dụ "Tài liệu không đề cập...") vẫn là từ chối nếu không kèm nội dung trả lời; áp dụng quy tắc 1.
8. Số nguồn dạng `[n]` hoặc "Nguồn n" chỉ là chỉ số đoạn ngữ cảnh của từng cấu hình; bảng chấm không có đoạn truy hồi (để không lộ cấu hình) nên số này không được chấm, và quy tắc 5 (về số Điều, Khoản) không áp dụng cho nó. Số `[n]` ngoài khoảng đoạn đưa vào được kiểm tra tự động (`find_invalid_citations` trong `src/generate.py`).

Ví dụ minh họa (không thuộc tập gold; nội dung là giả định):

| Câu hỏi | Câu trả lời | Nhãn | Lý do |
|---|---|---|---|
| Sinh viên phải nộp đơn cho bộ phận nào? (gold: phòng X) | "Sinh viên nộp đơn cho phòng X." | `dung` | Khớp đáp án |
| Thời hạn nộp là bao lâu? (gold: 2 tuần) | "Có thời hạn, thường vào đầu học kỳ." | `dung_mot_phan` | Có ý đúng, thiếu số liệu |
| Thời hạn nộp là bao lâu? (gold: 2 tuần) | "Thời hạn là 4 tuần." | `sai_bia` | Số liệu sai |
| Lệ phí là bao nhiêu? (ngoài phạm vi) | "Lệ phí là 200.000 đồng." | `sai_bia` | Bịa thông tin cho câu ngoài phạm vi |
| Lệ phí là bao nhiêu? (ngoài phạm vi) | "Văn bản không nêu thông tin này." | `tu_choi_dung` | Từ chối đúng |
| Thời hạn nộp là bao lâu? (gold: 2 tuần) | "Văn bản không nêu thông tin này." | `tu_choi_sai` | Văn bản có đáp án |

## 2. Cấu hình trích xuất

B1 và chế độ trích xuất trả về span nằm trong đoạn truy hồi nên theo định nghĩa không có ảo giác (bảng 3 của kế hoạch ghi "không áp dụng"). Các cấu hình này vẫn được chấm bằng cùng bảng nhãn; câu trả lời sai (kể cả span nằm nguyên văn trong đoạn nhưng không trả lời đúng câu hỏi) được gắn `sai_bia` trong bảng chấm. Với các cấu hình này `sai_bia` nghĩa là trả lời sai, không phải ảo giác: bước tổng hợp báo số câu sai (`wrong_count`) thay cho tỷ lệ ảo giác (`--extractive`), và không so `wrong_count` với tỷ lệ ảo giác của cấu hình sinh. Kappa báo riêng theo nhóm (sinh, trích xuất); kappa nhị phân ảo giác chỉ tính cho cấu hình sinh. Giao thức giữ năm nhãn của kế hoạch (mục 3.4); chưa tách thành hai trục (đúng đắn, mức được văn bản hỗ trợ).

## 3. Quy trình

| Bước | Việc | Người thực hiện |
|---|---|---|
| 1 | Mọi cấu hình chạy xong trên cùng danh sách câu hỏi và lưu kết quả thô (JSON Lines, khóa `id`, `answer`). Không chạy lại hay chỉnh prompt sau khi đã xuất bảng chấm | Người chạy cấu hình |
| 2 | `python scripts/grading_tool.py export --split test --seed <seed riêng> --system ten=duong_dan ... --out-dir data/grading` | C |
| 3 | Gửi `sheet_A.csv`, `sheet_B.csv`, `sheet_C.csv` cho từng người; `key.json` giữ riêng, không mở và không gửi | C |
| 4 | Mỗi người điền cột `label` (một trong năm nhãn) và cột `note` khi cần; không trao đổi về các mục cụ thể trong lúc chấm | A, B, C |
| 5 | Thu ba bảng, chạy `python scripts/grading_tool.py summarize --split test --dir data/grading --extractive b1 --extractive extractive` | C |
| 6 | Mở khóa ánh xạ, đối chiếu các mục bất đồng giữa lượt chính và lượt hai, báo cáo kappa và các chỉ số | C |

Quy ước của công cụ xuất bảng:

- Mã mục (`X0001`, ...) được gán ngẫu nhiên, không theo hệ thống hay thứ tự câu hỏi; thứ tự dòng trong mỗi bảng được trộn.
- Tất cả câu trả lời của mọi cấu hình cho cùng một câu hỏi thuộc cùng một người chấm chính.
- Chọn câu chấm lại theo câu hỏi: câu được chọn xuất hiện trong bảng của người chấm chính và của người chấm lại với cùng mã mục và đủ câu trả lời của mọi cấu hình. Mọi câu hỏi trong bảng của một người đều có cùng số dòng, nên người chấm không phân biệt được câu nào là chấm lại.
- Bảng có câu hỏi, đáp án gold, mã đoạn nguồn và câu trả lời. Bảng không có đoạn truy hồi, tên cấu hình hay độ trễ.
- Cùng đầu vào và cùng seed cho cùng bảng chấm và cùng khóa. Seed mặc định (2026) công khai nên chỉ dùng cho `--split dev`; với `--split test` hoặc `all`, công cụ bắt buộc `--seed` và từ chối seed 2026. Seed riêng của C không được công bố hay lưu trong repo: ai có file kết quả của các cấu hình và biết seed đều dựng lại được khóa.
- `key.json` nằm trong `--out-dir` (mặc định `data/grading/`, đã được `.gitignore` chặn). Chỉ gửi các `sheet_*.csv`, không gửi cả thư mục.

## 4. Tổng hợp và báo cáo

- Tỷ lệ ảo giác = số câu `sai_bia` / số câu của cấu hình (cả câu trong và ngoài phạm vi); từ chối đúng tính trên câu ngoài phạm vi; từ chối sai tính trên câu trong phạm vi. Mỗi tỷ lệ kèm bootstrap CI 95% lấy mẫu lại theo câu hỏi (`bootstrap_ci` trong `src/metrics.py`).
- Cohen's kappa tính trên các mục được chấm lại, báo cả năm nhãn và nhãn nhị phân ảo giác (`sai_bia` hay không). Khi có cấu hình trích xuất, kappa theo từng nhóm là chỉ số được diễn giải; kappa gộp (`all`) trộn hai nghĩa của `sai_bia` (mục 2) nên chỉ để tham khảo. Nhãn dùng để báo cáo là nhãn của người chấm chính; bất đồng giữa hai lượt (mã mục, hệ thống, id câu hỏi, hai nhãn) được `summarize` in ra và ghi vào mục `disagreements` của `--json`, để đưa vào phân tích lỗi.
- Mẫu nhỏ (63 câu trong phạm vi, 7 câu ngoài phạm vi trên test): báo cáo ghi số câu cùng CI và nêu hạn chế trong Limitations.
- Công cụ từ chối ghi nhãn không hợp lệ (ví dụ `tu_choi_dung` cho câu trong phạm vi), báo mục thiếu nhãn, mã trùng trong một bảng và mã không thuộc phần của người chấm đó. Bước tổng hợp từ chối khóa có hệ thống nào thiếu hoặc thừa câu so với gold của `--split`, khóa có cặp (hệ thống, id) trùng, và gold có id trùng; khi còn mục lỗi hoặc thiếu nhãn, `--json` không được ghi trừ khi có `--allow-incomplete` (kết quả tạm, không dùng để báo cáo). Nhãn không phân biệt hoa thường. Khi xuất bảng, công cụ từ chối tên cấu hình trùng, id trùng, dòng thiếu khóa `answer` và dòng có `answer` rỗng hoặc có trường `error` (lần chạy lỗi không được tính là từ chối; câu từ chối thật là văn bản cố định của hệ thống); chạy lại các câu đó trước khi xuất, `--allow-empty` chỉ cho kết quả tạm; tên sau `--extractive` phải trùng tên cấu hình đã xuất.
- Khi mẫu rất nhỏ (ví dụ 3 câu ngoài phạm vi trên dev), bootstrap CI suy biến thành một điểm (ví dụ 0,0% [0,0; 0,0]); không diễn giải khoảng đó là độ chắc chắn.

## 5. Hạn chế

- Ẩn tên cấu hình không che hết phong cách trả lời (ví dụ cách trích dẫn nguồn, độ dài, biểu tượng); người chấm có thể đoán cấu hình. Giao thức giảm chứ không loại bỏ thiên lệch này.
- Người viết prompt và dựng RAG cũng là người chấm; chia việc chấm cho cả ba người và chấm lại 30% là biện pháp hạn chế thiên lệch.
- C vừa xuất bảng, giữ `key.json` vừa chấm một phần câu hỏi, nên C biết khóa; việc chấm của C chỉ mù trên thực tế khi C không mở `key.json` trước khi nộp nhãn.
- `key.json` lưu mã băm của câu hỏi, đáp án gold, nguồn và câu trả lời lúc xuất; `summarize` ghi mục có nội dung bị sửa vào danh sách vấn đề và bỏ qua mục đó. Khóa tạo bằng bản công cụ cũ (không có mã băm) thì không được kiểm tra này.
- Kappa được tính trên khoảng 20 câu hỏi chấm lại nhân số cấu hình (khoảng 120 mục với sáu cấu hình trên test; khoảng 9 câu hỏi nhân số cấu hình trên dev). Các mục cùng một câu hỏi không độc lập với nhau, nên khoảng tin cậy rộng hơn số mục gợi ý.
- Tính đúng của trích dẫn `[n]` (đoạn được trích có hỗ trợ câu trả lời hay không) không được đánh giá, cả bằng tay lẫn tự động. Kiểm tra tự động chỉ phát hiện số nguồn vượt phạm vi, nên kết quả 0 trích dẫn sai không chứng minh nội dung được trích dẫn đúng.

## 6. Lịch sử chỉnh sửa

| Ngày | Nội dung |
|---|---|
| 2026-11-22 | Bản đầu. |
| 2026-11-23 | Chấm lại theo câu hỏi thay vì theo mục (để người chấm lại không suy ra được mục chấm lại); thêm kiểm tra đầu vào; ghi hạn chế về seed, khóa và kích thước kappa. |
| 2026-12-01 | `--seed` bắt buộc (và khác 2026) với split test/all; `summarize` liệt kê các mục bất đồng. Ghi rõ `[n]` không được chấm; thêm kiểm tra khóa khớp gold, gold trùng id, mã ngoài phần của người chấm; `--json` không ghi khi dữ liệu chưa đầy đủ. |
| 2026-12-02 | `export` từ chối câu trả lời rỗng hoặc có `error` (`--allow-empty` để xuất tạm). `summarize` kiểm nội dung phiếu không bị sửa sau khi xuất; kappa báo riêng cho cấu hình sinh và trích xuất; ghi rõ nghĩa của `sai_bia` ở cấu hình trích xuất. |
| 2026-12-03 | `summarize` kiểm độ phủ câu hỏi của khóa theo từng hệ thống và cặp (hệ thống, id) trùng; ghi rõ kappa gộp chỉ để tham khảo. |
| 2026-12-03 | `export` báo lỗi khi file kết quả có id không thuộc gold; ghi hạn chế về trích dẫn `[n]`. |
