# Quy trình rà soát

Mẫu 270 câu từ bốn nhóm EM ghép cặp (120/80/40/30), seed 42, 13 tầng; tổng trọng số 3.814. Chọn 30% từng nhóm (36/24/12/9) cho lượt C. Đã nhận đủ 81 phiếu: 70 cũ, 11 bổ sung, 189 ngoài mẫu. Tính Cohen's kappa trên nhãn A/C trước phân xử; hoàn thành phiếu không đồng nghĩa chốt nhãn. Phiếu C bổ sung chỉ lưu ID và nhãn trong `c_review_11_labels.csv`, SHA256 file gốc trong `review_source_metadata.json`.

- PhoBERT: 85.19% đồng thuận, κ=0.693375.
- XLM-R: 79.01% đồng thuận, κ=0.614610.
- Gold: 75.31% đồng thuận, kỳ vọng ngẫu nhiên 72.11%, κ=0.114754. Nhãn HỢP LỆ chiếm đa số ở cả hai lượt nên mức đồng thuận ngẫu nhiên cao; không coi tỷ lệ Gold là kết luận chất lượng ViQuAD.

## Phân xử bổ sung — Revision 2

Đối chiếu 27 ID, 52 tiêu chí (49 bất đồng A/C và 3 nhãn Revision 1 khác nhãn đồng thuận A/C). C xác nhận đồng ý 50 đề xuất; B phân xử 2 tiêu chí còn bất đồng ở ID `0019-0033-0001` (XLM-R SAI, Gold CẦN SỬA). A, B, C đã thảo luận và thống nhất Revision 2 (theo xác nhận tại review PR #44 ngày 07/12/2026). Xem [xác nhận của reviewer](https://github.com/htr08/DL-Group09-vietnamese-qa-rag/pull/44#pullrequestreview-6217517391). Ngày trên là ngày ghi nhận xác nhận, không phải ngày họp được xác minh riêng. Vai trò người tham gia: A — Nguyễn Hữu Hoà; B — Nguyễn Bá Hiển; C — Nguyễn Thị Hiền Trang, theo phân công trong báo cáo. Phiếu gốc giữ nội bộ; tên và SHA256 được lưu trong `review_source_metadata.json`.

`revision_2_adjudication.csv` ghi nhãn gốc A/C, Revision 1, Revision 2, xác nhận C hoặc kết luận B và căn cứ. Có 27 nhãn thay đổi (PhoBERT 6, XLM-R 12, Gold 9); 6 tiêu chí giữ nhãn thận trọng. Ba trường hợp từng khác nhãn đồng thuận đã được xử lý, hiện `same_a_c_final_changed.csv` không còn dòng bất nhất. Kappa vẫn tính trên 81 cặp A/C trước phân xử. Nhãn A/C, EM/F1, dự đoán, Gold gốc, thiết kế mẫu, taxonomy nguồn và trọng số không đổi; nhóm lỗi đủ điều kiện tính lại theo loại câu hỏi, trạng thái dự đoán và taxonomy như script.

## Taxonomy nguồn và nhóm lỗi hiện hành

Các cột `phobert_taxonomy` và `xlmr_taxonomy` là taxonomy nguồn trước Revision 2, giữ nguyên để bảo toàn lịch sử. Chúng không phải nhãn taxonomy đã phân xử lại. `classify()` chỉ thống kê lỗi đủ điều kiện (SAI và Gold HỢP LỆ), ưu tiên loại câu hỏi và trạng thái dự đoán trước taxonomy. Chín lượt dưới đây đều là NoAns có dự đoán không rỗng, nên được xếp False Answer, dù taxonomy nguồn là `gold_answerability_dispute`.

| Question ID | Mô hình | Taxonomy nguồn | Nhóm lỗi hiện hành | Trạng thái |
|---|---|---|---|---|
| `0001-0053-0005` | XLM-R | `gold_answerability_dispute` | False Answer | Đã có trước Revision 2 |
| `0002-0017-0002` | XLM-R | `gold_answerability_dispute` | False Answer | Đã có trước Revision 2 |
| `0009-0007-0005` | PhoBERT | `gold_answerability_dispute` | False Answer | Phát sinh sau Revision 2 |
| `0009-0007-0005` | XLM-R | `gold_answerability_dispute` | False Answer | Phát sinh sau Revision 2 |
| `0009-0009-0004` | XLM-R | `gold_answerability_dispute` | False Answer | Đã có trước Revision 2 |
| `0012-0010-0005` | XLM-R | `gold_answerability_dispute` | False Answer | Phát sinh sau Revision 2 |
| `0012-0033-0004` | PhoBERT | `gold_answerability_dispute` | False Answer | Đã có trước Revision 2 |
| `0013-0006-0005` | XLM-R | `gold_answerability_dispute` | False Answer | Đã có trước Revision 2 |
| `0017-0027-0002` | XLM-R | `gold_answerability_dispute` | False Answer | Phát sinh sau Revision 2 |
| `0007-0005-0004` | XLM-R | `false_refusal_descriptive` | Không thuộc lỗi đủ điều kiện | ĐÚNG; Gold CẦN SỬA; EM=0 |

Dòng cuối vẫn xuất hiện trong `aggregate/em0_correct_review_minimal.csv` vì bảng này giữ taxonomy nguồn của các lượt EM=0 nhưng chấm ĐÚNG; không được hiểu là lỗi False Refusal hiện hành. Các bảng 3.2/3.3 không đổi vì không sửa nhãn kết luận hoặc quy tắc gộp lỗi.

Bản 23 cột và 30 cột khác 58 trường; Revision 1 sửa 12 trường ở 8 ID. Lịch sử này giữ nguyên trong metadata và `review_revision_changes.csv`. Các file `em0_span_evidence.csv`, `gold_span_evidence.csv`, `manual_review_decisions.csv`, `review_open_cases.csv`, `c_review_11_labels.csv`, `noans_semantic_review.csv` và `review_revision_changes.csv` là hồ sơ tại thời điểm trước phân xử Revision 2, không phải bảng kết luận hiện hành. Không ghi đè hoặc suy diễn bằng chứng nguồn. Revision 1 có thể tái lập tại commit `bf6f1490bb43c332f1356be3dd2c911dabe7b36b`; Revision 2 dùng CSV hiện hành, log phân xử và `aggregate/`.

Sau phân xử có 164 lượt EM=0/ĐÚNG (81 PhoBERT, 83 XLM-R), gồm 118 lượt HasAns, trong đó 109 lượt không nằm trong 52 tiêu chí vừa rà. 189 ô bằng chứng Gold gốc vẫn có cờ câu mẫu; 9 ID trong số đó có căn cứ Gold riêng ở lượt này. Chưa kiểm toán ngữ nghĩa toàn bộ 270 câu. 15 đề xuất NoAns trước đây vẫn chỉ dùng cho kịch bản độ nhạy, không thay nhãn Revision 2. Khoảng giữa hai kịch bản không phải CI hoặc biên đầy đủ của sai số nhãn. Bảng 3.2/3.3 là kết quả có điều kiện theo nhãn phân tích, không suy rộng chất lượng ViQuAD. Dev gồm 66 lỗi EM (22 mỗi loại); Test chỉ SAI với Gold HỢP LỆ, loại lượt EM=0 vẫn đúng; không suy ra thay đổi tỷ lệ lỗi trên cùng quần thể.
