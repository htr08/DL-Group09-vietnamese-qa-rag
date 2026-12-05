# Review revision 1

The 30-column source workbook and recorded A/C labels are preserved. This working revision applies 12 field-level corrections on 8 IDs (7 Gold verdicts, 3 model verdicts, 2 taxonomy labels). All eight IDs are outside the second-review sample. Group approval of the source version and this revision is not established. The supplemental comparison and editing were assisted by ChatGPT; they are not new independent A/C annotations. Record this assistance in the project's required tool-use declaration.

Gold rubric used for this revision: a reference set containing an explicitly incorrect alternative is flagged CẦN SỬA even when another alternative is correct. A wrong or incomplete reference is not counted as an eligible model error. A model verdict is evaluated against the question and context; retain uncertain cases rather than force a binary conclusion. No official EM/F1, original reference text, prediction, design weight, or A/C labels were changed.

- `review_revision_changes.csv`: before/after values and rationales.
- `review_open_cases.csv`: unresolved rubric issues; no corresponding automatic relabeling.
- `gold_span_evidence.csv`: original generic-evidence IDs, counts and zero-based half-open character ranges in NFC/casefold/whitespace-collapsed context (null means no exact match). Empty Gold does not establish unanswerability. The ranges show textual presence only, not whether an answer is correct.
- `em0_span_evidence.csv`: analogous normalized context ranges for remaining EM=0 / ĐÚNG rows; these are not semantic judgments.
- For `0010-0004-0002`, retain XLM-R ĐÚNG: the context supports the predicted use of ducks for ornamental/display purposes. The original negative evidence cell is inconsistent with that conclusion. Gold remains CẦN SỬA. This note supersedes the contradictory rationale, not the original workbook.

Original evidence files stay local. The 11 incomplete C forms, remaining semantic checks, group approval, evidence access, formal freeze record and raw tracked files remain open.

## Supplementary NoAns review

`noans_semantic_review.csv` records case-specific findings based on question, context and model prediction for all 33 NoAns IDs with at least one EM=0/ĐÚNG verdict. No new final labels are applied.
