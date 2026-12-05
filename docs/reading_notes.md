# Reading notes – Extractive QA

Scope: notes from the original ACL Anthology abstracts and the published ViMRC challenge report (Section 4.3 and public-test results). The five bibliography keys below were also checked against `main:report/final/references.bib`. They record source claims, relevance to this project and limitations; they do not certify that any individual group member read the full papers.

## SQuAD 2.0 – Rajpurkar, Jia and Liang (2018)

- Source: https://aclanthology.org/P18-2124/ (DOI: 10.18653/v1/P18-2124); key `rajpurkar-etal-2018-know`.
- Contribution: adversarially written unanswerable questions augment extractive QA. The model must decide whether the supplied passage supports an answer, not merely identify a plausible span.
- Application: separate False Answer (answering a NoAns question) and False Refusal (abstaining on HasAns). Select the null threshold on Dev; use official EM/F1 and answerability diagnostics together.
- Limitation: English benchmark results do not establish Vietnamese performance or reliability on other domains.

## UIT-ViQuAD – Nguyen et al. (2020)

- Source: https://aclanthology.org/2020.coling-main.233/ (DOI: 10.18653/v1/2020.coling-main.233); key `nguyen-etal-2020-vietnamese`.
- Contribution: a Vietnamese MRC benchmark built for evaluation of span extraction. This is the first-version dataset paper, not the source of the NoAns extension.
- Application: the Vietnamese data provides the language-specific benchmark. Distinguish the original resource from the revision of version 2.0 used in our experiment.
- Limitation: benchmark questions and Wikipedia passages do not represent all legal or technical domains; exact-match failure may reflect reference wording as well as model error.

## PhoBERT – Nguyen and Tuan Nguyen (2020)

- Source: https://aclanthology.org/2020.findings-emnlp.92/ (DOI: 10.18653/v1/2020.findings-emnlp.92); key `nguyen-tuan-nguyen-2020-phobert`.
- Contribution: Vietnamese monolingual pretrained encoders; the paper evaluates Vietnamese POS, dependency parsing, NER and NLI.
- Application: choose PhoBERT-base as the monolingual encoder and retain its intended segmented-input pipeline.
- Limitation: the original downstream tasks do not prove an extractive QA advantage; our comparison also changes tokenization/decoding. The no-segmentation ablation is not a single-factor experiment.

## XLM-R – Conneau et al. (2020)

- Source: https://aclanthology.org/2020.acl-main.747/ (DOI: 10.18653/v1/2020.acl-main.747); key `conneau-etal-2020-unsupervised`.
- Contribution: masked-language-model pretraining at scale across 100 languages on filtered CommonCrawl, with cross-lingual transfer evaluation.
- Application: a multilingual comparator using its native subword tokenizer. Compare against the full PhoBERT pipeline under the same pinned test IDs, rather than as a controlled tokenizer-only or backbone-only ablation.
- Limitation: cross-lingual benchmark performance does not guarantee robustness to Vietnamese answerability errors or project-specific data.

## ViMRC Challenge – Nguyen et al. (2022)

- Source: https://doi.org/10.25073/2588-1086/vnucsce.340 ; accessible report https://arxiv.org/abs/2203.11400 ; key `nguyen2022vimrc`.
- Contribution: UIT-ViQuAD 2.0 combines answerable Vietnamese MRC questions with new unanswerable questions. The challenge reports a Public Test mBERT baseline of EM 53.55 and F1 63.03. The published corpus statistics list 3,821 Public Test questions (1,168 NoAns) in Section 4.3; our pinned HF validation snapshot contains 3,814 (1,161 NoAns).
- Application: use the original paper's mBERT baseline as B3, as specified by KPI (i). PhoBERT's F1 72.01 is 8.98 percentage points above B3, satisfying the stated numerical comparison.
- Limitation: B3 is an external reference, not a rerun on identical rows or configuration. The seven-question discrepancy is documented; its cause is not established. Do not claim a paired significance test against B3.
