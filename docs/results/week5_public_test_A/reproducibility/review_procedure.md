# Quy trình rà soát

Mẫu 270 câu từ bốn nhóm EM ghép cặp (120/80/40/30), seed 42, 13 tầng; tổng trọng số 3.814. Chọn 30% từng nhóm (36/24/12/9) cho lượt C. Đã nhận đủ 81 phiếu: 70 cũ, 11 bổ sung, 189 ngoài mẫu. Tính Cohen's kappa trên nhãn A/C trước phân xử; hoàn thành phiếu không đồng nghĩa chốt nhãn. Phiếu C bổ sung chỉ lưu ID và nhãn trong `c_review_11_labels.csv`, SHA256 file gốc trong `review_source_metadata.json`.

- PhoBERT: 85.19% đồng thuận, κ=0.693375.
- XLM-R: 79.01% đồng thuận, κ=0.614610.
- Gold: 75.31% đồng thuận, kỳ vọng ngẫu nhiên 72.11%, κ=0.114754. Nhãn HỢP LỆ chiếm đa số ở cả hai lượt nên mức đồng thuận ngẫu nhiên cao; không coi tỷ lệ Gold là kết luận chất lượng ViQuAD.

Nhãn kết luận Revision 1 giữ nguyên. Bản 23 cột và 30 cột khác 58 trường; Revision 1 sửa thêm 12 trường ở 8 ID. Chưa có xác nhận nhóm; danh sách trường khác A/C được sinh lại ở `same_a_c_final_changed.csv`; danh tính người phân xử chưa ghi nhận. Quy tắc đề xuất: đối chiếu trực tiếp câu hỏi-ngữ cảnh, xét đầy đủ nghĩa và khả năng trả lời; ghi căn cứ, người chốt và thời điểm; giữ trạng thái chưa chắc nếu không thống nhất. Không coi đề xuất là nhãn C hay nhãn đã chốt.

164 lượt EM=0/ĐÚNG gồm 48 lượt NoAns (33 ID, đã có nhận xét riêng; 15 ID cần xem lại) và 116 lượt HasAns chưa kiểm tra ngữ nghĩa đầy đủ; 189 bằng chứng Gold còn câu mẫu. `label_sensitivity.csv` so sánh giữ Revision 1 và áp dụng 15 đề xuất NoAns (đổi Gold sang HỢP LỆ, các dự đoán được nêu sang SAI). Đây là hai kịch bản, không phải CI hoặc biên đầy đủ của sai số nhãn. Các bảng 3.2/3.3 trong repo chỉ là kết quả có điều kiện theo nhãn tạm; không suy rộng chất lượng ViQuAD. Bảng Dev–Test không cùng mẫu số: Dev 66 lỗi EM (22 mỗi loại, gồm lệch span và Gold có vấn đề); Test chỉ SAI với Gold HỢP LỆ, loại các lượt EM=0 vẫn đúng. Không so sánh như thay đổi tỷ lệ lỗi trên cùng quần thể.

Theo phương án rà soát PR #39, giữ hai kịch bản nhãn trong báo cáo thay vì coi Revision 1 là kết luận đã chốt. Trạng thái trong `noans_semantic_review.csv` đã đồng bộ với 81 phiếu hoàn tất; các đề xuất và căn cứ ban đầu giữ nguyên. Người phân xử và xác nhận của nhóm chưa được ghi nhận; không tự điền hoặc suy diễn.
