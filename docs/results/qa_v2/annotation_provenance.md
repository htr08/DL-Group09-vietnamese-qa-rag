# Nguồn gốc nhãn và ánh xạ taxonomy

- Thành viên phụ trách: A.
- Bộ mẫu được xuất ngày 26/11/2026, seed 12.
- Bảng phân tích được bổ sung sau lần xuất mẫu V2.
- Người chịu trách nhiệm chuẩn bị `taxonomy_label` và `analysis_note`: thành viên A. Ngày xuất mẫu: 26/11/2026; ngày điều chỉnh taxonomy gần nhất được ghi ở cuối tài liệu.
- Phương pháp: A cung cấp question, context, Gold answer và prediction cho ChatGPT để gợi ý `taxonomy_label` và `analysis_note`; sau đó A đọc lại các mẫu, rà soát và điều chỉnh gợi ý trước khi tổng hợp CSV phân tích. Đây là quy trình AI hỗ trợ phân tích có người rà soát, không phải gán nhãn độc lập hoặc adjudication chính thức.
- Không có nhật ký người gán và timestamp riêng cho từng dòng; không thể khẳng định ai chỉnh từng nhãn ở từng thời điểm.
- CSV review gốc giữ `review_status=PENDING`, `manual_label` và `manual_notes` rỗng ở 66/66 dòng. W&B error analysis `tosm1v4k` cũng ghi trạng thái PENDING. Việc A rà soát gợi ý của AI là rà soát biên tập; không được ghi thành xác nhận độc lập trong các trường adjudication này.
- Chưa xác nhận độc lập toàn bộ nhãn taxonomy; không dùng từ “đã duyệt” hoặc “đã xác nhận” cho 66 nhãn.
- Không thay Gold, prediction hoặc F1.
- 18 trường hợp cần xem xét Gold: xem gold_checks.md.

## Ánh xạ về Bảng 5 của plan

Đây là ánh xạ phục vụ thống kê báo cáo, không phải
kết luận mọi trường hợp nghi vấn Gold đều là lỗi mô hình.
Nhóm sai số liệu/thực thể được mở rộng để chứa lỗi ngữ nghĩa.
`error_type` là nhóm lỗi do bộ phân tích tạo ra; `taxonomy_label` mô tả nguyên nhân định tính. Việc gộp Bảng 5 ưu tiên nguyên nhân chính trong taxonomy, không đồng nhất một-một với `error_type`. Hai taxonomy mơ hồ `gold_context_ambiguity` và `question_type_mismatch` được tách theo `error_type` nguồn như bảng chi tiết bên dưới. Nhóm “Sai số liệu/thực thể hoặc ngữ nghĩa” là nhóm mở rộng để bao quát lỗi thực thể, quan hệ, sự kiện và thời gian; đây không phải tên nhóm nguyên văn trong plan.

| Taxonomy | Nhóm báo cáo | Số mẫu |
|---|---|---:|
| false_refusal_descriptive | Nhầm câu không có đáp án | 5 |
| false_refusal_factoid | Nhầm câu không có đáp án | 13 |
| gold_answerability_dispute | Nhầm câu không có đáp án | 7 |
| gold_context_ambiguity | Nhầm câu không có đáp án | 1 |
| gold_context_ambiguity | Sai số liệu/thực thể hoặc ngữ nghĩa | 2 |
| question_premise_mismatch | Nhầm câu không có đáp án | 6 |
| question_type_mismatch | Nhầm câu không có đáp án | 2 |
| question_type_mismatch | Sai số liệu/thực thể hoặc ngữ nghĩa | 1 |
| span_extra_clause | Sai biên span | 4 |
| span_extra_modifier | Sai biên span | 5 |
| span_too_short | Sai biên span | 5 |
| wrong_actor_or_entity | Sai số liệu/thực thể hoặc ngữ nghĩa | 4 |
| wrong_entity_or_relation | Sai số liệu/thực thể hoặc ngữ nghĩa | 5 |
| wrong_event_or_scope | Sai số liệu/thực thể hoặc ngữ nghĩa | 2 |
| wrong_event_or_semantics | Sai số liệu/thực thể hoặc ngữ nghĩa | 2 |
| wrong_time_reference | Sai số liệu/thực thể hoặc ngữ nghĩa | 2 |

## Tổng hợp

| Nhóm | Số mẫu |
|---|---:|
| Sai biên span | 14 |
| Nhầm câu không có đáp án | 34 |
| Sai số liệu/thực thể hoặc ngữ nghĩa | 18 |
| Tổng | 66 |

### Bảng chéo `error_type` × nhóm Bảng 5

| `error_type` nguồn | Sai biên span | Nhầm câu không có đáp án | Sai số liệu/thực thể hoặc ngữ nghĩa | Tổng |
|---|---:|---:|---:|---:|
| `wrong_span` | 14 | 0 | 8 | 22 |
| `false_negative` | 0 | 22 | 0 | 22 |
| `false_positive` | 0 | 12 | 10 | 22 |
| **Tổng** | **14** | **34** | **18** | **66** |

Tiêu chí gộp: `span_extra_*` và `span_too_short` thuộc nhóm sai biên span; các nhãn false-refusal, answerability dispute và premise/type mismatch thuộc nhóm nhầm câu không có đáp án; các nhãn `wrong_*` thuộc nhóm sai số liệu/thực thể hoặc ngữ nghĩa. Riêng `gold_context_ambiguity` và `question_type_mismatch` được chia theo `error_type` nguồn để giữ nguyên cách phân loại đã dùng trong bảng taxonomy: các trường hợp `false_negative`/`false_positive` thuộc nhóm nhầm câu không có đáp án, còn `wrong_span` thuộc nhóm sai số liệu/thực thể hoặc ngữ nghĩa. Bảng chéo được tính lại từ 66 dòng CSV phân tích.

Mẫu chia đều 22/22/22, không đại diện cho tần suất lỗi
của toàn bộ Dev. Các nhóm trên không thay thế danh sách
nghi vấn Gold và không xác nhận nhãn đã được duyệt.

Ngày 29/11/2026: điều chỉnh taxonomy của
0130-0018-0005 thành wrong_entity_or_relation theo review.
