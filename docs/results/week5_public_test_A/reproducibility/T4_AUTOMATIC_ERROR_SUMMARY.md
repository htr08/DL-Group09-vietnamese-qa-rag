# Week 5 – T4: Reproducible paired Public-Test error analysis

## Reproducibility and provenance

- Evidence ZIP SHA256: `dbf2eba7a3f46899ed1b10db8263c80044a0cbe962129fcf5af0da9e561edb47`.
- Evidence internal payload files verified: **29/29**.
- Source commit: `1fe16cb9c6ae4314fdf549436d78942fc619f7a8`.
- Source tree SHA256: `59eebf7c842d4607159daae43b844fc955fb1ef14a754fa19d32a5914d4669e2`.
- Project metric implementation: `src/qa_metrics.py` (SHA256 `3c37f10cc6c4be705d37c284bb7ac76c5baa50c7e155e61aa9336800bb21a342`).
- Dataset: `taidng/UIT-ViQuAD2.0` revision `406f09a45cc106a8f7b7fd0c25078883fe58cb1f`, split `validation`, n=3,814.
- Predictions were read from the frozen evidence; raw official prediction files were cross-checked against per-question records.
- EM/F1 were recomputed with the project's own metric implementation and matched the stored per-question and aggregate metrics.
- No training, checkpoint changes, Test threshold tuning, or repeat inference was performed.

## Official Public-Test metrics

| Model | Threshold from Dev | EM | F1 |
|---|---:|---:|---:|
| phobert | 0.2479505539 | 61.04% | 72.01% |
| xlmr | 0.5627174377 | 52.86% | 63.09% |

## Paired exact-match outcomes

| Group | Questions |
|---|---:|
| both_wrong | 1107 |
| phobert_only_wrong | 379 |
| xlmr_only_wrong | 691 |
| both_correct_control | 1637 |

## Coarse automatic error types

| Model | Type | Count |
|---|---|---:|
| phobert | `false_answer` | 431 |
| phobert | `false_refusal` | 309 |
| phobert | `span_mismatch` | 746 |
| xlmr | `false_answer` | 530 |
| xlmr | `false_refusal` | 525 |
| xlmr | `span_mismatch` | 743 |

**Important:** `span_mismatch`, `false_answer`, and `false_refusal` are deterministic, coarse categories derived from EM, Gold answerability, and prediction emptiness. They do not identify semantic causes and must not be presented as manually adjudicated taxonomy labels.

## Manual-review sample

- Total: **270 questions**, seed `42`.
- Quotas: 120 both wrong; 40 PhoBERT-only wrong; 80 XLM-R-only wrong; 30 both-correct controls.
- Within each pairwise group, sample allocation across automatic-error sub-strata uses proportional largest-remainder allocation. Rows are selected without replacement by a single NumPy Generator after sorting IDs; the seed and stratum population/sample counts are saved.
- `design_weight = population_in_substratum / sample_in_substratum`. The sample is disproportionate across pairwise groups by design; do not report unweighted sample proportions as population error rates.
- Đây là mẫu được chọn để rà soát; nhãn kết luận cuối được lưu riêng trong bảng kết quả của A.

## How to reproduce

```bash
python analyze_week5_public_test.py --evidence A_WEEK5_FINAL_TEST_EVIDENCE.zip --source A_WEEK5_SOURCE.zip --out A_WEEK5_T4_ERROR_ANALYSIS --seed 42
```

## Files

- `PAIRED_TEST_ALL_3814.csv`: all paired predictions and recomputed metrics.
- `PAIRED_TEST_ERROR_REVIEW_270.csv`: seeded manual-review sample.
- `PAIRED_TEST_ERROR_REVIEW.xlsx`: same sample with dropdown validation.
- `WEEK5_T4_SUMMARY.json`: machine-readable provenance, checks, metrics, and sampling details.
- `T4_AUTOMATIC_ERROR_SUMMARY.md`: this report.
- `analyze_week5_public_test.py`: reproducible analysis code.
