# Week 5 Public Test provenance

## Recorded source snapshot and evidence

Formal pre-test freeze approval is not evidenced. The archive records one completed evaluation per model, not proof of global run uniqueness. Checkpoint bytes are not in the two archives. The archive distribution links and integrity checks are recorded below.

- Source commit: `1fe16cb9c6ae4314fdf549436d78942fc619f7a8`.
- Source archive SHA-256: `ae1b56bdf3b508c10083369337f24d2a0d06427ac9a331aff7af0699564db727`.
- Evidence archive SHA-256: `dbf2eba7a3f46899ed1b10db8263c80044a0cbe962129fcf5af0da9e561edb47`.
- Evidence payload checksums: **29/29 verified**.
- Pinned source files: **79**.
- Original recorded raw source-tree hash: `59eebf7c842d4607159daae43b844fc955fb1ef14a754fa19d32a5914d4669e2`.
- Canonical LF-normalized source-tree hash: `e09900c17498207fd38710b31d75682f3f91db33de63c61be934adbd5d85bcd0`.
- Dataset revision: `406f09a45cc106a8f7b7fd0c25078883fe58cb1f`, 3,814 questions / 19 titles.
- Context/title overlap checks: Train–Dev context 0; Test context overlap 0; Test title overlap 0.

## Inference provenance

- Inference-only execution: no training and no Test threshold tuning.
- Dev-selected thresholds retained: PhoBERT `0.2479505539`; XLM-R `0.5627174377`.
- Feature counts: PhoBERT **4,153**; XLM-R **4,954**.
- Public Test: PhoBERT EM/F1 **61.04/72.01**; XLM-R **52.86/63.09**.
- Paired bootstrap (10,000 resamples): EM difference **8.18 pp** (95% CI 6.50–9.81); F1 difference **8.92 pp** (95% CI 7.44–10.40).

## W&B references

- PhoBERT run `e6fe67b4`: https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/e6fe67b4
- XLM-R run `35ed9bf2`: https://forge.coreweave.com/wandb/nhom09-vi-qa-rag/vi-qa-rag/runs/35ed9bf2

The evidence package also contains `wandb_pending.json` records for both runs. The run IDs and URLs are preserved, but those pending markers mean the archive alone does not prove the final external sync state; check the W&B pages before claiming synchronization is complete.

## Portable source hash

The original run manifest stores the raw tree hash, which differs across CRLF/LF checkouts. The updated `analyze_week5_public_test.py` computes the canonical LF-normalized tree hash as well. The archive SHA remains the primary identity of the frozen source package.

## Local provenance files

Use `provenance/phobert/` and `provenance/xlmr/` for distinct run, pending, started and completed records. The redundant flat XLM-R `wandb_run.json` is archived; use the per-model files. `evidence_archive_sha256sums.json` is the original archive inventory (not a local file manifest). Local subset checksums are listed in `provenance/local_checksums.json`.

## Evidence archive access

- [Shared evidence folder](https://drive.google.com/drive/folders/1RiWBy4saQdPHkC5BEtVU7jWva0GO_FRS?usp=sharing)
- [A_WEEK5_FINAL_TEST_EVIDENCE.zip](https://drive.google.com/file/d/1fNL1xQlWILzFR1rYHUI31HdnFUJ0Tpe1/view) (5,768,203 bytes); SHA-256 `dbf2eba7a3f46899ed1b10db8263c80044a0cbe962129fcf5af0da9e561edb47`.
- [A_WEEK5_SOURCE.zip](https://drive.google.com/file/d/15Y7UOC02caugo77W_krJ7na-BxL-kXgU/view) (1,846,277 bytes); SHA-256 `ae1b56bdf3b508c10083369337f24d2a0d06427ac9a331aff7af0699564db727`.

2026-12-05: Drive metadata SHA-256 and byte sizes match the original archives. Download is enabled for the connected account; access for individual reviewers has not been independently verified. Use the group-approved sharing permissions; do not redistribute the raw dataset publicly.
