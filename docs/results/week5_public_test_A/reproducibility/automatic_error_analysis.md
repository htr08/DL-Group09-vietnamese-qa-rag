# T4 automatic error summary

## Official Public Test (3,814 questions)

| Model | Exact match | Span mismatch | False Answer | False Refusal |
|---|---:|---:|---:|---:|
| PhoBERT | 2,328 | 746 | 431 | 309 |
| XLM-R | 2,016 | 743 | 530 | 525 |

These are coarse rule-based diagnostics computed from answerability and EM over the full Public Test. They are **not** the 14-label review taxonomy and do not by themselves establish semantic causes.

## Working review revision 1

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

False Answer + False Refusal: PhoBERT 76,95% (CI 95%: 68,90–85,45%) và XLM-R 82,87% (CI 95%: 76,67–89,25%).

270 IDs; 13 strata; weight sum 3,814; eligible errors 66/94. Stratified percentile bootstrap B=10,000, seed 42. Nhãn kết luận chưa được nhóm xác nhận. Reproduce with `scripts/recalculate_week5_review.py`.
