# W&B và provenance thí nghiệm

Các ID sau được trích từ evaluation_record.json.
Đây là evaluation run ID, không phải training run ID.

| Thí nghiệm | EM (%) | F1 (%) | Threshold | W&B |
|---|---:|---:|---:|---|
| A_v2_phobert_lr2e-5_seed12_nbest20 | 51.1922 | 66.2341 | -0.076855183 | [y3uf1ks9](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/y3uf1ks9) |
| A_v2_phobert_lr3e-5_seed12_nbest20 | 54.0101 | 67.9759 | -1.430055618 | [4gpwf2ba](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/4gpwf2ba) |
| A_v2_phobert_lr5e-5_seed123_nbest20 | 56.0332 | 70.1402 | -1.219979763 | [5kw90932](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/5kw90932) |
| A_v2_phobert_lr5e-5_seed12_nbest1 | 54.5159 | 69.1367 | 0.229227781 | [9ipkxxgm](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/9ipkxxgm) |
| A_v2_phobert_lr5e-5_seed12_nbest10 | 54.9133 | 70.3350 | 0.247950554 | [bqznjic1](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/bqznjic1) |
| A_v2_phobert_lr5e-5_seed12_nbest20 | 54.9133 | 70.3350 | 0.247950554 | [j212ro7f](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/j212ro7f) |
| A_v2_phobert_lr5e-5_seed12_nbest5 | 54.9133 | 70.3350 | 0.247950554 | [oe245lvr](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/oe245lvr) |
| A_v2_phobert_lr5e-5_seed42_nbest20 | 55.3468 | 69.5577 | -2.023808718 | [macyyccm](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/macyyccm) |
| A_v2_phobert_noseg_lr5e-5_seed12_nbest20 | 36.1272 | 43.8055 | 0.948032141 | [fsrcrbhv](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/fsrcrbhv) |
| A_v2_xlmr_whitespace_lr5e-5_seed12_nbest20 (lịch sử) | 34.5737 | 41.7256 | 1.627282381 | [65osbily](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/65osbily) |



## Các lần chạy huấn luyện, tiền xử lý và phân tích

| Experiment | W&B run |
|---|---|
| PhoBERT LR 2e-5 seed12 | [s7f3xdj7](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/s7f3xdj7) |
| PhoBERT LR 3e-5 seed12 | [0m2fob0h](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/0m2fob0h) |
| PhoBERT LR 5e-5 seed12 | [f14reeji](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/f14reeji) |
| PhoBERT seed42 | [ni7xpzbg](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/ni7xpzbg) |
| PhoBERT seed123 | [30stk87j](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/30stk87j) |
| XLM-R whitespace (lịch sử) training | [eapdlg83](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/eapdlg83) |
| NoSeg V2 training | [40yy80bv](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/40yy80bv) |
| XLM-R whitespace (lịch sử) preprocessing | [vbo87dqg](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/vbo87dqg) |
| NoSeg V2 preprocessing | [v26ubq20](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/v26ubq20) |
| B1 Domain Dev | [1ooq4uiu](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/1ooq4uiu) |
| Error analysis | [tosm1v4k](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/tosm1v4k) |
| Bootstrap | [15jdh81r](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/15jdh81r) |
| Decoder ablation | [k82psygj](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/k82psygj) |
| Three-seed aggregation | [zgxrksmk](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/zgxrksmk) |
| XLM-R subword (hiện hành) training | [3gynf1gu](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/3gynf1gu) |
| XLM-R subword (hiện hành) evaluation | [w5mdb297](https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/w5mdb297) |

Nguồn: nhật ký notebook V2 gốc và W&B API của lần chạy XLM-R mới.


Tên run đã được cập nhật trên W&B ngày 29/11/2026.

| Run ID | Display name |
|---|---|
| f14reeji | A_phobert_lr5e-5_seed12_train |
| 40yy80bv | A_phobert_noseg_lr5e-5_seed12_train |
| eapdlg83 | A_xlmr_wordboundary_lr5e-5_seed12_train |
| 3gynf1gu | A_xlmr_subword_lr5e-5_seed12_train |

Giữ nguyên run ID, metrics và checkpoint.


## Evidence lịch sử

- Training Tuần 3: w81nmhkx, o977pz63, jrduerjp.
- Checkpoint Kaggle lịch sử: i0pttl2l.
- Official V2: training f14reeji, evaluation j212ro7f.
- Không trộn metrics của các checkpoint khác nhau.
