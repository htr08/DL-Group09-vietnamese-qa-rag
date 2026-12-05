# Week 5 review procedure

- The 270-row manual-review sample was selected with seed 42 from four paired-EM groups: 120 both wrong, 80 XLM-R only wrong, 40 PhoBERT only wrong and 30 both-correct controls.
- Design weights sum to 3,814. The 13 strata are the combinations of `pair_group` and `sampling_substratum`.
- The second-review sample is 30% within each group: 36/120 both-wrong, 24/80 XLM-R-only-wrong, 12/40 PhoBERT-only-wrong and 9/30 both-correct.
- The workbook records C as the second reviewer. Of 81 selected rows, 70 are complete and 11 remain `CẦN HỘI Ý`; 189 rows are outside the second-review sample.
- Cohen's kappa uses A/C labels before final adjudication and only the 70 complete rows: PhoBERT 0.779676; XLM-R 0.669291; Gold 0.031621. The report's weighted tables use final labels, not the pre-adjudication labels used for kappa.
- Three model-specific final labels differ despite A and C agreeing, across two unique IDs: PhoBERT `0017-0027-0002`; PhoBERT and XLM-R `0012-0028-0008`. The final adjudicator is not identified in the workbook.
- 164 model-specific rows are `EM=0` but finally labelled ĐÚNG (82 per model; 125 unique IDs, 39 shared). They require semantic review; do not automatically relabel.
- 189 Gold evidence cells still contain a generic phrase (175 HỢP LỆ, 11 CẦN SỬA, 3 CHƯA CHẮC). This is an evidence-documentation limitation, not proof that all 175 Gold labels are wrong.
- The full question/context/Gold worklists must remain local and must not be committed.

## Version control

The 30-column source differs from the 23-column PR baseline in 58 verdict fields. Working revision 1 changes 12 further fields on 8 IDs outside the C sample. See the two separate change logs and `review_revision_notes.md`. No A/C labels or completion states were modified. Neither transition has recorded group confirmation. Kappa continues to use the original 70 completed A/C pairs only.

Supplementary review: `noans_semantic_review.csv` records case-specific findings for all 33 NoAns IDs in the EM=0/ĐÚNG subset. These are separate proposed findings, not new A/C labels. Retain the currently reported 70 completed A/C pairs and 11 pending.
