# T4 automatic error summary

## Official Public Test (3,814 questions)

| Model | Exact match | Span mismatch | False Answer | False Refusal |
|---|---:|---:|---:|---:|
| PhoBERT | 2,328 | 746 | 431 | 309 |
| XLM-R | 2,016 | 743 | 530 | 525 |

These are coarse rule-based diagnostics computed from answerability and EM over the full Public Test. They are **not** the 14-label review taxonomy and do not by themselves establish semantic causes.

## Review Revision 2

| Mô hình | Nhóm lỗi | Số mẫu | Tỷ trọng có trọng số (%) | CI 95% (%) |
|---|---|---:|---:|---:|
| PhoBERT | Trả lời khi không có đáp án (False Answer) | 21 | 31,37 | 23,37–38,86 |
| PhoBERT | Từ chối dù có đáp án (False Refusal) | 32 | 46,28 | 40,17–54,02 |
| PhoBERT | Sai biên span | 1 | 1,50 | 0,00–4,85 |
| PhoBERT | Sai thực thể/quan hệ/sự kiện/ngữ nghĩa | 14 | 20,85 | 12,51–28,81 |
| XLM-R | Trả lời khi không có đáp án (False Answer) | 29 | 30,33 | 24,05–36,13 |
| XLM-R | Từ chối dù có đáp án (False Refusal) | 52 | 54,78 | 49,01–61,29 |
| XLM-R | Sai thực thể/quan hệ/sự kiện/ngữ nghĩa | 14 | 14,90 | 8,76–20,83 |

XLM-R không có lỗi sai biên span đủ điều kiện trong Revision 2 (0/95); nhóm này không có dòng trong CSV tổng hợp.

False Answer + False Refusal: PhoBERT 77,65% (CI 95%: 69,73–85,91%) và XLM-R 85,10% (CI 95%: 79,17–91,24%).

270 IDs; 13 strata; weight sum 3,814; eligible errors 68/95. Stratified percentile bootstrap B=10,000, seed 42. A, B, C đã thảo luận và thống nhất Revision 2 (theo xác nhận tại review PR #44 ngày 07/12/2026).

Current source: `aggregate/table_3_3_error_taxonomy.csv` and `aggregate/week5_recalculation_summary.json`. Reproduce with `scripts/recalculate_week5_review.py --input data/week5_review_labels_270.csv --out <new_external_dir> --bootstrap 10000 --seed 42`. The table is conditional on Revision 2, not the 15-NoAns sensitivity scenario or a full semantic audit. See `label_sensitivity.csv` for the two scenarios and `review_procedure.md` for source taxonomy caveats. Revision 1 is historical and reproducible at commit `bf6f1490bb43c332f1356be3dd2c911dabe7b36b`.
