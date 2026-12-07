# Ghi chú đọc tài liệu

## Đọc hiểu trích xuất — ghi chú nguồn Tuần 5

- [SQuAD 2.0](https://aclanthology.org/P18-2124/): câu không đáp án đòi hỏi quyết định từ chối; ngưỡng chọn trên Dev.
- [UIT-ViQuAD](https://aclanthology.org/2020.coling-main.233/): bộ đọc hiểu tiếng Việt phiên bản đầu; không nhầm với phần mở rộng NoAns của ViMRC.
- [PhoBERT](https://aclanthology.org/2020.findings-emnlp.92/): encoder đơn ngữ; các tác vụ trong bài không trực tiếp chứng minh ưu thế QA.
- [XLM-R](https://aclanthology.org/2020.acl-main.747/): tiền huấn luyện đa ngôn ngữ; so sánh hệ thống không cô lập tokenizer.
- [ViMRC](https://doi.org/10.25073/2588-1086/vnucsce.340): mBERT 53,55 EM/63,03 F1 trên 3.821 câu (1.168 NoAns); snapshot nhóm 3.814 (1.161 NoAns). Chỉ so sánh mô tả. Ghi chú dựa trên tóm tắt nguồn ACL và báo cáo ViMRC; không xác nhận cá nhân đã đọc toàn văn.

## Truy hồi thông tin (Retrieval) — ghi chú nguồn (Hiển, B)

- [BM25 (Robertson & Zaragoza, 2009)](https://doi.org/10.1561/1500000019): khung xếp hạng xác suất kinh điển dựa trên TF-IDF và chuẩn hóa độ dài tài liệu; nhanh, mạnh khi khớp thuật ngữ chính xác nhưng phụ thuộc từ khóa trùng lặp.
- [DPR (Karpukhin et al., 2020)](https://aclanthology.org/2020.emnlp-main.550/): truy hồi dày dùng hai bộ mã hóa (bi-encoder) và tích vô hướng trong không gian vector liên tục, vượt hạn chế đồng nghĩa của từ khóa thưa.
- [BGE-M3 (Chen et al., 2024)](https://aclanthology.org/2024.findings-acl.137/): mô hình embedding đa ngôn ngữ, đa độ dài ngữ cảnh (tới 8192 token) huấn luyện bằng tự chưng cất tri thức, phù hợp cho tiếng Việt và truy hồi liên ngôn ngữ.
- [RRF (Cormack et al., 2009)](https://doi.org/10.1145/1571941.1572114): công thức hợp nhất không cần huấn luyện, có một hằng số làm mượt $k$ dựa trên nghịch đảo thứ hạng $1/(k + r)$, kết hợp ổn định nhiều bộ truy hồi mà không cần chuẩn hóa thang điểm.
