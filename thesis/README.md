# Thesis files (LAUNCH URS template)

These files are written to drop into the official **Texas A&M LAUNCH URS Thesis Template** on Overleaf (version 6.0, Fall 2024; main file `2425URSTemplate.tex`, `\documentclass[12pt]{report}`, IEEE references). The template's own style file and title page aren't reproduced here, so this folder doesn't compile on its own.

## Setup (once)
1. Link your TAMU NetID to Overleaf (overleaf.com/edu/tamu), then open the template: "Texas A&M LAUNCH URS Thesis Template" → **Open as Template**.
2. In the main file, fill in the macros:
   - `\tamumanuscripttitle`: working title "Deep AUC Maximization for Imbalanced Melanoma Classification". **TODO: finalize once the novel direction is chosen.**
   - `\tamufullname`: Kade Ryan Leslie Mertins (as in university records).
   - In `01-TitlePage.tex`, keep `\MakeUppercase{\tamumanuscripttitle}` and `\MakeUppercase{\tamufullname}` (don't type the title/name directly); fill in the advisor line in section (5) and delete the secondary-advisor line.
   - `\tamuchairone`: Dr. Tianbao Yang
   - `\tamugradmonth` / `\tamugradyear`: **TODO: confirm the program completion date.**
   - Leave the lines marked "Do not change" alone (paper type, degree, title page, ToC).
3. Copy files from `data/` here into the template's `data/` folder:

| This folder | Template file | How |
|---|---|---|
| `02-ResearchComplianceCert.tex` | `data/02-ResearchComplianceCert.tex` | replace only the body text |
| `04-Abstract.tex` | `data/04-Abstract.tex` | keep the template's header block |
| `05-Dedication.tex` | `data/05-Dedication.tex` | body text |
| `06-Acknowledgements.tex` | `data/06-Acknowledgements.tex` | text under the template's subsections |
| `07-Nomenclature.tex` | `data/07-Nomenclature.tex` | entries into the template's table |
| `08-Chapter1.tex` … `11-Chapter4.tex` | same names | replace the whole file |
| `Chapter5.tex` … `Chapter7.tex` | new files | add `\include{data/Chapter5}` etc. after `11-Chapter4` (the template has 4 chapter slots) |
| `12-References.bib` | `data/12-References.bib` | replace |

4. Figures go in `figures/` (PNG by default).

## Template conventions
- Chapters are `\chapter{...}`, sections `\section{...}`.
- Cite with `\cite{key}` (IEEE style; natbib is off by default).
- Figures and tables share one continuous counter (template setting). Captions are small italic.
- Add packages only in the template's "student defined packages" block.

**TODO:** get the current URS Thesis Formatting Guide and Manual from the LAUNCH URS Resources page (the 2024–25 PDF links were broken on 2026-11-30) and check required pages, word minimum, and deadlines.
