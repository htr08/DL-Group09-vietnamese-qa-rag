# Chỉ mục JSON metrics QA V2

Repository giữ một bản canonical cho mỗi cặp JSON trùng byte. Các file nằm trong thư mục từng experiment được giữ làm bản chuẩn vì chúng đi cùng predictions và n-best của run tương ứng.

| Alias đã loại bỏ | File canonical được giữ | SHA256 | Ghi chú |
|---|---|---|---|
| `../official_checkpoint.json` | `A_v2_phobert_lr5e-5_seed12_nbest20/evaluation_record.json` | `3ef87a9d7f900cd2f1f66bce97e318d5166c18bd2a0efe43aaa84683010cd6ff` | PhoBERT V2 chính |
| `../clean_dev_summary.json` | `A_v2_phobert_lr5e-5_seed12_nbest20/summary.json` | `3420dd142d78c0d72afa7aeeae0c8b7d64fdf1159ea157ac5d92613914be95f2` | PhoBERT V2 chính |
| `xlmr_result.json` | `A_v2_xlmr_lr5e-5_seed12_nbest20/evaluation_record.json` | `8dba8c17b2efa02c7fe9fc7259af07d8a98f6049940c391c84a59640290c69c2` | **XLM-R whitespace lịch sử** (run `65osbily`), không phải XLM-R native subword |
| `phobert_noseg_result.json` | `A_v2_phobert_noseg_lr5e-5_seed12_nbest20/evaluation_record.json` | `bdf815dd40feb7c3feb8089774da8690f778b355335c85169690a9d7620cada6` | PhoBERT NoSeg lịch sử |

Bốn cặp đã được so sánh byte-for-byte trước khi xóa alias. Tên thư mục `A_v2_xlmr_lr5e-5_seed12_nbest20` được giữ để bảo toàn đường dẫn evidence cũ; không dùng nó để trỏ tới kết quả XLM-R native subword. Kết quả native subword hiện hành nằm tại `../xlmr_subword/evaluation/` và được liên kết trong README QA V2.

Notebook/evidence ZIP sinh ra có thể còn bản sao tiện dụng; Git repository chỉ giữ các đường dẫn canonical ở bảng trên.
