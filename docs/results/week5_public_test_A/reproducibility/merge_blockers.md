# Week 5 merge blockers

- Group confirmation of the 30-column source version and working revision 1 is not recorded. Review the 58-field historical verdict delta and the 12-field revision delta separately.
- 48 of the 164 EM0/ĐÚNG model rows now have supplementary NoAns findings (33 IDs). The 116 HasAns rows still need semantic verification; 189 original generic Gold evidence cells have only supplemental span-presence diagnostics and selected concrete rationales. Eleven rubric cases remain unresolved. Do not describe them as independently confirmed.
- 11 selected C forms remain incomplete; 189 outside the C sample; 200 without completed second review. Final adjudicator identity not recorded. Kappa on the existing 70 pairs is unchanged.
- Legacy raw ViQuAD CSV/XLSX/DOCX and full paired CSV are archived outside the working tree by explicit local opt-in. Commit their removal to remove them from the current branch tree; previous commits retain their contents. No history rewrite is performed. Check redistribution permissions and repository history with the maintainers.
- Evidence and source archive URLs are recorded in `PROVENANCE.md`; Drive SHA-256 and sizes match the original archives. Individual reviewer permissions and checkpoint availability remain unverified. W&B sync remains unconfirmed. Formal pre-test freeze approval is not established by the recorded source snapshot alone.
- B3 source and five citation keys checked; expanded reading notes and detailed LaTeX are prepared. Final shared-report integration and group acceptance remain pending. The old DOCX is archived and is not authoritative.

See `review_revision_notes.md` for the supplemental review and its provenance. No Git write operations are performed by this patch.

- Supplementary NoAns audit: 33 IDs have case-specific findings; proposed revisions are not accepted labels. Complete HasAns semantic review and Gold evidence review separately.
