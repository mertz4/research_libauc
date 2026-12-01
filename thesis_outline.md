# Thesis Outline and Plan

*Created 2026-11-30 after reading the example thesis (Shantanu Thorat, "Are AI-Generated Texts Detectable? An Experimental Study using the LibAUC Library," URS thesis, May 2024, advisor Dr. Yang). This is the thesis Prof. Yang referred to as having "contributions on datasets and also method for evaluation."*

## What the example shows is expected

**Format (template, required by LAUNCH):** title page, research compliance certification, table of contents, abstract, dedication, acknowledgments (contributors + funding sources), nomenclature, numbered chapters, references. Same pages for everyone; using them isn't copying. ⚠️ Check LAUNCH's formatting guide / official template.

**Length:** ~18 pages of main text in 4 chapters (Introduction ~4, Methods ~8, Results ~6, Conclusion ~1), plus ~7 pages of front matter and references.

**Where Shan's novelty is:**
- A new dataset: 2,000 essays rewritten by 8 LLMs via AWS Bedrock (test-only).
- A new evaluation angle: out-of-distribution and adversarial test sets.
- Applying LibAUC to AI-text detection ("to our knowledge, not done before").

→ The within-patient AUC idea is the same *kind* of contribution (an evaluation method).

## How this thesis differs (keep it clearly my own)

| | Shan's thesis | Mine |
|---|---|---|
| Problem | AI-text detection, generalization to new domains | rare-disease detection under 1.8% imbalance |
| Main question | does LibAUC beat published baselines? | is the AUC loss itself the reason for any gain? |
| Design | compares against other teams' reported results | controlled: same start, same budget, BCE + sampler control |
| Uncertainty | single numbers | patient-level bootstrap CIs + paired tests |
| Threshold | picked from the training-set score distribution | picked on validation, frozen for test |
| Data issue | domain shift | patient leakage → grouped, stratified split |

Strengths to lean into: controls, confidence intervals, held-out threshold, honest null results.

Rules for not indirectly copying: use the template's structure, but write my own story, motivation, section names, and examples. Don't paraphrase his sentences (e.g., his metric explanations); explain metrics from my own notes and examples (`libauc_study_notes.md` Part 3–4, `experiment_notes.md` Part 14).

## Outline

**Front matter:** title, compliance certification, table of contents, abstract, dedication, acknowledgments (incl. the AI-use note from the report), nomenclature (AUROC, AUPRC, pAUC, AUC, BCE, AUCM, PESG, TPR/FPR, CI, CE).

| Chapter | Contents | Sources | When |
|---|---|---|---|
| **1. Introduction** | 1.1 Melanoma and imbalance (98%-accuracy hook); 1.2 Why accuracy and BCE fall short; 1.3 Ranking metrics (AUROC, AUPRC, pAUC); 1.4 Deep AUC maximization and LibAUC; 1.5 Research questions and contributions (novel part, pending Prof. Yang) | report intro; `libauc_study_notes.md` Parts 3–4 | December |
| **2. Related Work** (short) | deep learning for skin lesions (Esteva et al.); SIIM-ISIC 2020 competition; AUC maximization (Yuan et al. 2021, LibAUC 2023); noisy labels / ugly-duckling, depending on direction | report references + new reading | December |
| **3. Data** | SIIM-ISIC 2020; class/diagnosis breakdown; patient leakage; grouped, stratified split + table | report Dataset; `experiment_notes.md` Part 3 | December |
| **4. Methods** | 4.1 Preprocessing and augmentation; 4.2 Model; 4.3 Training conditions and controls; 4.4 Tuning protocol; 4.5 Evaluation (metrics, threshold, bootstrap) | report Methodology; notes Parts 1, 5, 9, 10, 15 | December |
| **5. Results** | test table; fine-tuning vs. CE; overfitting from oversampling; pilot check | notes Parts 8, 11, 13 | preliminary now, final in spring |
| **6. Proposed Method** | the novel component | notes Parts 2, 12, 16 | spring |
| **7. Conclusion and Future Work** | | | spring |

**December "halfway" = chapters 1–4 + a preliminary chapter 5.**

## Open questions
- Is there an official LAUNCH LaTeX template (Overleaf)? Use it from the start.
- Thesis title: drop "Preliminary Study Plan"; decide once the novel direction is settled.
- Novel direction: noise-robust pAUC vs. patient-aware AUC (pilot result weakened the first; discuss with Prof. Yang).
