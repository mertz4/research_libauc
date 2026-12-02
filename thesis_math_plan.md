# Math to Add to the Thesis (plan)

*Created 2026-12-01. The current Chapter 1 is a rough draft with no equations. Plan: add the math later, where it fits in Sections 1.2–1.4, and possibly expand it into a fuller derivation (for example, in an appendix or the Methods chapter). Each item below has a plain-language version and LaTeX for later. Notation and exact forms marked ⚠️ must be checked against the cited papers before use.*

**Notation (to define once, at the start of 1.2):**
- Training set of images x with labels y ∈ {0, 1} (1 = melanoma); n₊ melanomas, n₋ benign.
- Model score (logit) z = h_w(x) with weights w; probability p = σ(z), where σ is the sigmoid.
- Melanoma scores s_i (i = 1…n₊), benign scores s_j (j = 1…n₋).

---

## Section 1.2: Why accuracy and cross-entropy fall short

**1. Binary cross-entropy (pointwise loss).** Each image is graded on its own.
```latex
\ell_{\mathrm{BCE}}(x, y) = -\big[\, y \log \sigma(z) + (1 - y)\log\big(1 - \sigma(z)\big) \big]
\qquad
L_{\mathrm{BCE}}(w) = \frac{1}{n}\sum_{k=1}^{n} \ell_{\mathrm{BCE}}(x_k, y_k)
```
*Point to make:* with 98% benign images, about 98% of the terms in the average are benign, so the rare class barely affects the loss.

**2. (Optional) Accuracy under imbalance.** The all-benign model:
```latex
\mathrm{Accuracy} = \frac{n_-}{n_+ + n_-} = \frac{32{,}542}{33{,}126} \approx 0.982
```

---

## Section 1.3: Ranking metrics

**3. AUROC as a fraction of correctly ordered pairs.**
```latex
\mathrm{AUROC} = \frac{1}{n_+ n_-} \sum_{i=1}^{n_+} \sum_{j=1}^{n_-} \mathbb{1}\left[ s_i > s_j \right]
```
*Point to make:* defined over pairs; 0.5 = random, 1 = perfect; unaffected by how rare melanoma is.

**4. Precision, recall, and AUPRC.**
```latex
\mathrm{Precision} = \frac{TP}{TP + FP}, \qquad \mathrm{Recall} = \frac{TP}{TP + FN}
```
AUPRC (computed as average precision): ⚠️ check the sklearn definition used.
```latex
\mathrm{AP} = \sum_{k} (R_k - R_{k-1})\, P_k
```
*Point to make:* random baseline = prevalence (≈ 0.018).

**5. Partial AUROC (FPR ≤ β).** Only count benign lesions among the highest-scoring β fraction (β = 0.1). ⚠️ Also state the standardized (McClish) version that is reported.
```latex
\mathrm{pAUC}(\beta) = \frac{1}{n_+ \lceil \beta n_- \rceil} \sum_{i=1}^{n_+} \sum_{j \in \mathcal{N}_\beta} \mathbb{1}\left[ s_i > s_j \right]
```
where 𝒩_β = the ⌈β n₋⌉ highest-scoring benign lesions.

---

## Section 1.4: Deep AUC maximization and LibAUC

**6. Why AUROC can't be trained directly.** The indicator 𝟙[s_i > s_j] is a step: its gradient is 0 almost everywhere and undefined where scores tie.
```latex
\frac{\partial}{\partial s_i} \mathbb{1}[s_i > s_j] = 0 \quad \text{(wherever it exists)}
```

**7. Surrogate loss: replace the step with a smooth penalty.** Square loss on the pairwise shortfall with margin m:
```latex
L_{\mathrm{sq}}(w) = \frac{1}{n_+ n_-} \sum_{i=1}^{n_+} \sum_{j=1}^{n_-} \big( m - (s_i - s_j) \big)^2
```
*Point to make:* smooth (differentiable), but still about 9 million training pairs per evaluation.

**8. The decomposition: skip the pairs.** (Derivation in `experiment_notes.md` Part 18.)
```latex
L_{\mathrm{sq}}(w) = \big( m - (\mu_+ - \mu_-) \big)^2 + \mathrm{Var}_+(s) + \mathrm{Var}_-(s)
```
where μ₊, μ₋ are the class means and Var₊, Var₋ the class variances. Key steps: E[D²] = (E[D])² + Var(D); E[D] = m − (μ₊ − μ₋); Var(P − N) = Var(P) + Var(N) for independent P, N. Include the worked 8-pair check (0.505 = 0.505).

**9. From the decomposition to AUCM's min–max form.** Two identities:
```latex
\mathrm{Var}_+(s) = \min_{a} \mathbb{E}\big[(s - a)^2 \mid y = 1\big],
\qquad
x^2 = \max_{\alpha} \big( 2\alpha x - \alpha^2 \big)
```
which give (⚠️ check the exact AUCM objective in Yuan et al., ICCV 2021, including the class-prevalence weighting and the α ≥ 0 constraint that makes it a margin loss):
```latex
\min_{w, a, b}\; \max_{\alpha \ge 0}\;
\mathbb{E}\big[(h_w(x) - a)^2 \mid y = 1\big]
+ \mathbb{E}\big[(h_w(x) - b)^2 \mid y = 0\big]
+ 2\alpha \big( m - \mathbb{E}[h_w(x) \mid y = 1] + \mathbb{E}[h_w(x) \mid y = 0] \big)
- \alpha^2
```
*Point to make:* a and b settle at the class means; α settles at the gap shortfall. Everything is an expectation over single images, so it can be estimated from a batch.

**10. Stochastic optimization.** Full gradient descent vs. stochastic (one random batch B_t of 64 images):
```latex
w_{t+1} = w_t - \eta\, \nabla_w L(w_t)
\quad\longrightarrow\quad
w_{t+1} = w_t - \eta\, \nabla_w \ell(w_t; B_t),
\qquad \mathbb{E}\big[\nabla_w \ell(w; B_t)\big] = \nabla_w L(w)
```
*Point to make:* each batch gradient is noisy but correct on average and ~362× cheaper (23,190 / 64).

**11. PESG (sketch).** Descent for (w, a, b), ascent for α, plus the anchor toward the reference weights w₀ (⚠️ check exact update and projection in Yuan et al. 2021 / LibAUC docs):
```latex
(w, a, b) \leftarrow (w, a, b) - \eta \big( \nabla_{w,a,b} \ell + \gamma\, (w - w_0) \big),
\qquad
\alpha \leftarrow \max\big(0,\; \alpha + \eta\, \nabla_\alpha \ell \big)
```
*Point to make:* γ is `epoch_decay`; the reference point w₀ moves to the current weights at each learning-rate decay.

---

## Placement and to-dos
- 1.2: items 1 (and optionally 2). 1.3: items 3–5. 1.4: items 6–11.
- Items 8–11 may be too long for the introduction. Option: keep a short version in 1.4 (items 6, 7, the result of 8, and the final AUCM form), and put the full derivation and PESG in Methods or an appendix. **TODO: decide.**
- **TODO:** check every ⚠️ item against Yuan et al. (2021) and the LibAUC documentation.
- **TODO:** number only the equations referred to in the text (`equation`); use `equation*` / `align*` for the rest (template convention).
