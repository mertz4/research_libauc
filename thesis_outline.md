# Thesis Outline and Plan

*Updated 2026-12-01. **Not in the URS program** (clarified 2026-12-01). The thesis is for a research/directed-studies course with Dr. Yang, who sets expectations and assigns the grade. The official LAUNCH URS LaTeX template is used **for formatting only**. Thesis files live in `thesis/` (see `thesis/README.md` for setup).*

**TODO:** the URS title page says "Submitted to the Undergraduate Research office... designation as an Undergraduate Research Scholar," which isn't true here. Either note in emails that the template is used only for formatting, or edit those lines (e.g., to the course number). **TODO:** ask Dr. Yang what format and length he expects, and what counts as complete this semester. **Option:** apply to URS in a future summer if eligible.

## LAUNCH / URS reference (only if applying to URS later; formatting info still useful)
- Submitting to LAUNCH is how the URS program is completed: a written thesis, a public presentation, and a final thesis approval process.
- Approved theses go into the public Undergraduate Research Collection of OAKTrust.
- Official Overleaf template: "Texas A&M LAUNCH URS Thesis Template" (v6.0, Fall 2024): `report` class, `\chapter`/`\section`, Times 12pt, double spaced, IEEE references, files in `data/`.
- Questions: thesis@tamu.edu; LaTeX issues: support@overleaf.com.
- **TODO:** download the current URS Thesis Formatting Guide and Manual from the LAUNCH URS Resources page; confirm the word minimum (an April 2025 info session said ≥ 5,500 words), required vs. optional pages, and deadlines.
- **TODO:** ask whether this thesis also counts toward a separate honors designation (thesis@tamu.edu or honors advisor).

## Approach (decided)
- **Problem:** rare-disease detection under severe imbalance (1.76% melanoma in SIIM-ISIC 2020), where accuracy is misleading and models are trained with BCE but judged by ranking metrics.
- **Main question:** does AUC-oriented training (LibAUC's AUCM + PESG) improve detection over BCE, and is any gain due to the loss itself or to oversampling melanomas?
- **Design:** controlled comparison. All conditions share a cross-entropy-pretrained starting checkpoint, the same preprocessing, and the same number of iterations; a BCE + sampler control separates the loss from the oversampling.
- **Data handling:** patient-level, label-stratified split to prevent leakage.
- **Tuning:** equal budget per condition, winners chosen on validation; test used once.
- **Evaluation:** AUROC, AUPRC, and partial AUROC; threshold metrics at a validation-chosen 90%-sensitivity threshold; patient-level bootstrap CIs and paired comparisons; null results reported as such.
- **Novel component:** **TODO, pending Prof. Yang.** Candidates: noise-robust partial-AUC training (motivation weakened by the pilot check; see `experiment_notes.md` Part 13) or patient-aware (within-patient) AUC evaluation/training (Part 16).

## Outline

**Front matter (template order):**
| Page | Status |
|---|---|
| Title page | template macros; **TODO: title, completion date, name as in Howdy** |
| Research Compliance Certification | drafted; **TODO: confirm "no approval needed" with Prof. Yang** |
| Table of Contents | automatic |
| Abstract | **TODO: write last** |
| Dedication | **TODO: write (yours)** |
| Acknowledgements | drafted; **TODO: personalize; confirm funding; check LAUNCH rules on AI disclosure** |
| Nomenclature | drafted (13 terms); **TODO: confirm PESG's full name; update as chapters are written** |

**Chapters:**
| # | Chapter | Contents | Sources | When |
|---|---|---|---|---|
| 1 | Introduction | melanoma and imbalance; why accuracy and BCE fall short; AUROC, AUPRC, pAUC; deep AUC maximization and LibAUC; research questions and contributions (**TODO: novel part**) | report intro; `libauc_study_notes.md` Parts 3–4 | December |
| 2 | Related Work (short) | deep learning for skin lesions; SIIM-ISIC 2020; AUC maximization; noisy labels or patient context (**TODO: depends on direction**) | report references + **TODO: new reading (2–3 SIIM-ISIC papers)** | December |
| 3 | Data | SIIM-ISIC 2020; class/diagnosis breakdown; patient leakage; split + table | report Dataset; notes Part 3 | December |
| 4 | Methods | preprocessing; model; conditions and controls; tuning; evaluation; implementation | report Methodology; notes Parts 1, 5, 9, 10, 15 | see Methods plan |
| 5 | Results | | notes Parts 8, 11, 13 | spring |
| 6 | Proposed Method | the novel component | | spring |
| 7 | Conclusion and Future Work | | | spring |

## Methods plan
Methods is the chapter most likely to change in spring (planned: earlier CE checkpoint, more seeds, possibly 5-fold cross-validation, the novel method). Split it into:
- **Stable now (write in December):** preprocessing and augmentation; model; the three conditions and why the BCE + sampler control exists; iterations vs. epochs; checkpoint selection on validation; evaluation metrics, threshold rule, bootstrap; implementation.
- **Placeholder (fill in spring):** which CE checkpoint, the final tuning grid, number of seeds, single test set vs. cross-validation, the novel method.
- **Decided (2026-12-01):** a partial Methods chapter is drafted now (`thesis/data/11-Chapter4.tex`): everything implemented so far, plus a "Planned Changes" section. TODOs mark what to update in spring.

## Math (planned)
Chapter 1 is a rough draft without equations. **TODO:** add the math to Sections 1.2–1.4 later (and possibly a fuller derivation in Methods or an appendix). Plan, with LaTeX for each equation: `thesis_math_plan.md`.

## Open items
- **TODO:** thesis title (once the novel direction is settled).
- **TODO:** novel direction (discuss with Prof. Yang, including the pilot result).
- **TODO:** check whether ISIC metadata records how each diagnosis was confirmed (better test for the noisy-label idea).
- **TODO:** the small report fix (images resized to 256, cropped to 224).
