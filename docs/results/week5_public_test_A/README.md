# Week 5 Extractive QA Public Test

## Canonical evidence

- Recorded source snapshot commit: `1fe16cb9c6ae4314fdf549436d78942fc619f7a8`.
- Dataset revision: `406f09a45cc106a8f7b7fd0c25078883fe58cb1f`; 3,814 questions, 19 titles.
- Evidence archive SHA-256: `dbf2eba7a3f46899ed1b10db8263c80044a0cbe962129fcf5af0da9e561edb47`; source archive SHA-256: `ae1b56bdf3b508c10083369337f24d2a0d06427ac9a331aff7af0699564db727`.
- 30-column source workbook: `A_HOA_270_RASOAT_LAN_CUOI(1).xlsx` (30 columns; SHA-256 `248446f4be829ce2cb68f4bcaf15238fa6a05f639bb70aeb9546139b46dfe15a`), retained outside the repository because it contains question/context/Gold text.
- The sanitized file `data/week5_review_labels_270.csv` contains IDs, question type, design strata/weights, predictions, EM/F1, working review labels and second-review metadata only. It contains no question/context/Gold-answer text.

## Official Public Test metrics

- PhoBERT-base: EM 61.04%, F1 72.01%.
- XLM-R-base: EM 52.86%, F1 63.09%.
- Paired bootstrap (10,000): EM difference 8.18 pp (95% CI 6.50–9.81); F1 difference 8.92 pp (95% CI 7.44–10.40).
- Features: 4,153 PhoBERT; 4,954 XLM-R. Thresholds were selected on Dev and held fixed on Test.

## Working review revision 1

- 270 IDs, 13 design strata, weight sum 3,814.
- PhoBERT: 189 ĐÚNG, 74 SAI, 7 CẦN ĐỐI CHIẾU.
- XLM-R: 148 ĐÚNG, 104 SAI, 18 CẦN ĐỐI CHIẾU.
- Gold: 217 HỢP LỆ, 47 CẦN SỬA, 6 CHƯA CHẮC.
- Eligible errors: PhoBERT 66, XLM-R 94.
- 81 selected for second review, 70 completed, 11 pending, 189 outside.
- 12 corrections on 8 IDs, all outside the second-review sample. Group approval remains unrecorded. See `reproducibility/review_revision_notes.md`.

## Reproduction

- `scripts/recalculate_week5_review.py` recomputes Tables 3.2, 3.3, 3.5 and Dev–Test comparison from the sanitized labels.
- `scripts/analyze_week5_public_test.py` verifies the frozen source/evidence archives, official predictions and sample construction. It uses LF-normalized source-tree hashing and unique TEMP extraction folders.
- Aggregate outputs and provenance are under `reproducibility/aggregate/` and `reproducibility/provenance/`.
- Canonical editable report: [`extractive_qa_week5.tex`](../../../report/final/sections/extractive_qa_week5.tex).

## Version history and limitations

The 23-column PR baseline, 30-column source workbook and working revision 1 are distinct. The initial transition changed 58 verdict fields; revision 1 changes 12 additional fields (10 verdicts, 2 taxonomy). The group has not confirmed either transition. The original workbook and A/C labels remain unchanged. `review_version_verdict_delta.csv` describes only the first transition; `review_revision_changes.csv` describes the second. Of 164 EM0/ĐÚNG model rows, 48 across 33 NoAns IDs now have separate supplementary findings; 116 HasAns model rows and 189 original generic Gold-evidence rows still need semantic verification. None of the new NoAns findings changes the current working labels. Legacy raw review CSV/XLSX, DOCX and paired CSV are archived outside the worktree; the next cleanup commit removes them from the current tree. Earlier Git history is unchanged. See `reproducibility/merge_blockers.md`.

## Evidence archive access

- [Shared evidence folder](https://drive.google.com/drive/folders/1RiWBy4saQdPHkC5BEtVU7jWva0GO_FRS?usp=sharing)
- [A_WEEK5_FINAL_TEST_EVIDENCE.zip](https://drive.google.com/file/d/1fNL1xQlWILzFR1rYHUI31HdnFUJ0Tpe1/view) (5,768,203 bytes); SHA-256 `dbf2eba7a3f46899ed1b10db8263c80044a0cbe962129fcf5af0da9e561edb47`.
- [A_WEEK5_SOURCE.zip](https://drive.google.com/file/d/15Y7UOC02caugo77W_krJ7na-BxL-kXgU/view) (1,846,277 bytes); SHA-256 `ae1b56bdf3b508c10083369337f24d2a0d06427ac9a331aff7af0699564db727`.

2026-12-05: Drive metadata SHA-256 and byte sizes match the original archives. Download is enabled for the connected account; access for individual reviewers has not been independently verified. Use the group-approved sharing permissions; do not redistribute the raw dataset publicly.

## Minimal paired data and reproducibility

`reproducibility/paired_test_3814_minimal.csv` retains IDs, predictions, scores and error classes; it omits question, context and Gold text. Join by ID to the pinned dataset for restricted review. `reproducibility/noans_semantic_review.csv` records the 33 supplementary NoAns findings; no final or A/C labels were changed. Rebuild a private review worklist outside Git with `python scripts/join_week5_review_context.py --out /external/path/week5_review_private.csv`. The pinned dataset is `taidng/UIT-ViQuAD2.0`.
