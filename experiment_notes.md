# Experiment Notes

**Start here:** Part 15 is the report handoff. Results are in Part 13; concepts are explained in Part 14; the spring plan is in Part 12 (cross-validation details and why an earlier checkpoint in Part 17); how AUCM works, with the derivation, in Part 18; Prof. Yang's feedback, the backup thesis idea, files, and the Grace how-to are in Part 16.

## Part 1 — Image Pipeline

### Step 1: Resize once (before training)
- Script: `scripts/resize_images.py`, submitted with `scripts/resize_images.slurm` (CPU-only job on Grace).
- Reads originals from `melanoma/jpeg/train`, writes 256×256 copies to `melanoma/jpeg_256/train`. Originals are never modified.
- Only change: resize to 256×256 (and convert to RGB). Nothing else is saved to disk.
- Non-square photos get slightly squashed. Most Kaggle solutions for this dataset did the same and it worked fine.

**Why:**
- Many originals are thousands of pixels wide. Shrinking them on the fly every epoch would leave the GPU waiting on image loading. Resizing once makes every later run fast.
- 256 instead of 224 leaves margin for the random 224×224 crop during training.

### Step 2: Preprocessing during training (on the fly, not saved)

| Applied to | Step |
|---|---|
| All images | Normalize with ImageNet mean/std |
| Training only | Random 224×224 crop, random horizontal/vertical flips, small random rotation, mild color jitter |
| Validation/test only | Center 224×224 crop (no randomness) |

**Why normalize:** DenseNet121 was pretrained on ImageNet and expects inputs in that range.

**Why augment training images:** there are only ~400 training melanomas, so the model could memorize those specific photos. Random variation forces it to learn what melanoma looks like in general. It also teaches the model to ignore irrelevant details (photo orientation, a clinic's lighting), the same kind of shortcut we worried about with patient leakage.

**Rule: every change must keep the label true.** Only vary what shouldn't affect the diagnosis.

| Change | Mimics | Safe because |
|---|---|---|
| Rotation / flips | Camera held at a different angle | A lesion has no "right way up" |
| Small crop | Slightly different framing | 224 of 256 keeps almost all of the lesion |
| Color jitter | Different cameras or lighting | Kept mild so real color cues remain (melanoma often has multiple or unusual colors) |

Too much cropping could cut out the lesion; extreme color changes could hide real clues. That's why the changes are small.

**Why no randomness for validation/test:** evaluation must be identical every time so results are reproducible and comparable.

### Fairness
All three conditions (BCE, BCE + sampler, AUCM) use exactly this pipeline. No extra steps like hair removal or color correction, to keep the methods identical and simple.

### Report fix (next Overleaf edit)
The report says images are "resized to 224×224." Change it to: "resized to 256×256 and randomly cropped to 224×224 during training (center-cropped for evaluation)."

---

## Part 2 — Thesis Direction (chosen 2026-11-19, pending Prof. Yang's input)

**Idea:** Make partial-AUC training robust to likely mislabeled benign lesions, since most benign labels in SIIM-ISIC aren't biopsy-confirmed.

**Goal: a better model, not finding mislabeled lesions.** Train a model that still catches melanoma with few false alarms, even though some training labels are probably wrong and we can't know which (no biopsy).

**The problem:** pAUC trains hardest on the most melanoma-like "benign" lesions (hard negatives). Those are exactly where wrong labels are most likely, so regular pAUC can teach the model "melanoma-looking = benign."

**The fix:** be less trusting of suspicious hard negatives so they can't mislead training (e.g., downweight "unknown"-diagnosis negatives, skip the very top-scoring ones, or downweight negatives that stay high-scoring throughout training).

**Bonus (not the goal):** the method flags the lesions it trusted least. Showing which ones it flagged is evidence it works, and those cases could deserve a second look.

**How to prove it:**
1. **Controlled noise test (main evidence):** relabel a known fraction of training melanomas as benign (5/10/20%). Show regular pAUC degrades as noise increases and the new method degrades less. Works because we know exactly which labels are wrong.
2. **Real data (supporting):** compare BCE, AUCM, regular pAUC, and the new method at low FPR. Caveats: ~90 test melanomas (small gains may be inconclusive), and test labels are noisy too, so also report on test images with a known diagnosis.
3. **Behavior analysis (supporting):** show which images were downweighted (mostly "unknown" diagnoses?).

**Timeline:** December = baselines + pilot check (diagnoses of the top-scoring benign test images). The noise-robust method is spring work.

**Ask Prof. Yang:** his ICCV paper is "*Robust* Deep AUC Maximization," so check whether pAUC with noisy negatives is still open, and what existing robust-pAUC / noisy-label AUC work to build on.

---

## Part 3 — Data Split (done 2026-11-23)

Script: `scripts/make_split.py` (submitted with `scripts/make_split.slurm`). Output: `melanoma/split.csv` (image_name, patient_id, target, diagnosis, split). Seed 42. Every method reuses this file.

| Split | Images | Melanomas | Patients | % images | Melanoma rate |
|---|---|---|---|---|---|
| Train | 23,190 | 408 | 1,440 | 70.0% | 1.76% |
| Val | 4,969 | 87 | 309 | 15.0% | 1.75% |
| Test | 4,967 | 89 | 307 | 15.0% | 1.79% |
| Total | 33,126 | 584 | 2,056 | | |

No patient appears in more than one split (checked by the script).

**How it works:** `StratifiedGroupKFold` cuts the data into 20 chunks (~5% of images each, ~1,656 images / ~29 melanomas / ~103 patients). Each chunk keeps whole patients together (group) and has about the same melanoma rate (stratified). 3 chunks → test, 3 → val, 14 → train. Chunks aren't exactly equal because patients can't be split.

**Why:**
- **Grouped by patient:** a patient's photos share skin, lighting, and sometimes the same lesion. A patient in both train and test lets the model recognize the person, inflating test scores (leakage).
- **Stratified:** labels are per image and 427 of 428 melanoma patients also have benign images, so a purely grouped split could leave the sets with very different melanoma counts.
- **Fixed seed, saved once:** every method is tested on exactly the same images.

**Leakage vs. memorization:** the split doesn't stop the model from memorizing training patients (that's overfitting, handled by augmentation and choosing the checkpoint on validation). It makes sure val/test patients are complete strangers, so any memorization shows up as a lower score instead of being hidden. Note that DualSampler repeats the ~408 training melanomas often, which is a memorization risk that augmentation helps with.

---

## Part 4 — Environment (done 2026-11-23)

venv: `/scratch/group/optmai/kademertins/melanoma/venv` (load `GCCcore/12.3.0 Python/3.11.3`, then `source venv/bin/activate`). Install with `--no-cache-dir` so big downloads don't fill the home quota.

Installed: torch 2.5.1+cu121, torchvision 0.20.1, libauc 2.0.1, pillow, pandas, scikit-learn. Login node grace2 has a Quadro RTX 6000 GPU.

LibAUC 2.0.1 API (from `scripts/check_env.py`):
- `AUCMLoss(margin=1.0, imratio=None, version='v1', device=None)`: `margin` = required gap between melanoma and benign scores; `imratio` = melanoma rate the loss assumes.
- `PESG(params, loss_fn, lr=0.1, mode='sgd', clip_value=1.0, weight_decay=1e-05, epoch_decay=0.002, momentum=0.9, ...)`: takes the loss so it can also update *a*, *b*, *α*. `epoch_decay` = the anchor pulling weights back toward the starting checkpoint.
- `DualSampler(dataset, batch_size, labels=None, shuffle=True, num_pos=None, sampling_rate=0.5, random_seed=2023)`: `sampling_rate` = *r*, the melanoma fraction of each batch.

---

## Part 5 — Training Script (`scripts/train.py`, written 2026-11-23)

The methodology turned into code. One script; the condition is chosen by flags, so all conditions share the exact same code path (a fairness guarantee). Built in 7 pieces.

### Piece 1: Dataset + preprocessing (`MelanomaDataset`)
- Reads `split.csv`, keeps one split (train/val/test). Every part of the code reads the same file, so no method sees different images.
- Labels are floats (0.0/1.0) because both losses compare one score against a number. Also stored as a list (`targets`) because DualSampler needs all labels up front.
- Train vs. eval preprocessing as in Part 1. Images are opened lazily (only when requested) by several CPU workers in parallel so the GPU doesn't wait.
- **Normalize with ImageNet mean/std** (mean 0.485/0.456/0.406, std 0.229/0.224/0.225 for R/G/B): `ToTensor` turns pixels into 0–1, then `(value − mean) ÷ std` centers them around 0 (mostly −2 to +2). DenseNet's pretrained weights were learned on ImageNet images normalized this way, so our images must look the same to it. These are ImageNet's own per-channel averages/spreads over ~1.2M images, shipped with the weights (check: `DenseNet121_Weights.IMAGENET1K_V1.transforms()`).
- Later: pAUC losses need each image's index too (one-line change).

### Piece 2: Model (`build_model`)
- DenseNet121 with ImageNet weights; the 1,000-class last layer is replaced with one output (1024 → 1). One score per image is all ranking needs.
- The output is a **logit** (any number; higher = more melanoma-like). **Sigmoid** squashes it into 0–1 without changing the order, so AUROC is the same either way.
- **BCE** (`BCEWithLogitsLoss`) takes the raw logit (sigmoid inside, more numerically stable). **AUCM** takes sigmoid scores in 0–1, because its margin of 1.0 is designed for that range; with raw logits the model could satisfy the margin just by making its numbers bigger.
- `--init`: start from a saved checkpoint instead of ImageNet (how all three conditions share the CE starting point). When a checkpoint is given, the ImageNet download is skipped.

### Piece 3: Batch sampling (`build_train_loader`, `build_eval_loader`)
- `random`: plain shuffle, batch 64 → ~1.1 melanomas per batch, many with none.
- `dual`: DualSampler, fraction *r* of every batch is melanoma.
- *r* = 0.5 (LibAUC default). Tradeoff: more melanoma–benign pairs per batch vs. the 408 training melanomas repeating often (~once every 13 batches at batch 64) → memorization risk, countered by augmentation. A hyperparameter to revisit.
- Batch 64 fits easily in the RTX 6000's 24 GB.
- The seed is passed to both samplers (part of the "3 seeds" control).
- `drop_last=True`: skip the last smaller batch so no odd batch has a different melanoma ratio.
- Val/test: fixed order, every image once, never oversampled (scores are only honest at the real 1.8% rate).

### Piece 4: Losses + optimizers (`build_loss_and_optimizer`, `decay_learning_rate`)
| | BCE conditions | AUCM |
|---|---|---|
| Loss | `BCEWithLogitsLoss` | `AUCMLoss(margin=1.0, imratio=r)` |
| Optimizer | Adam | PESG |
| Learning rate | 1e-4 | 0.1 |
| Weight decay | 1e-5 | 1e-5 |
| Anchor | none | `epoch_decay=0.003` |

- **Why the learning rates differ so much:** the number means different things.
  - PESG (SGD-style): step = lr × gradient. Gradients are tiny (~0.001–0.01), so 0.1 × 0.01 ≈ 0.001.
  - Adam: step ≈ lr × (gradient ÷ its typical size) ≈ lr × ~1, so 1e-4 → ~0.0001.
  - So actual steps end up similar. Swapping them breaks things (PESG at 1e-4 barely moves; Adam at 0.1 wrecks the pretrained weights). Fairness = same tuning budget, not the same number.
- `imratio = r`: AUCM should assume the melanoma rate it actually sees in batches.
- `epoch_decay`: the anchor pulling weights toward the starting checkpoint, so AUCM fine-tunes instead of wandering. 0.003 from LibAUC's examples.
- **Learning rate ÷10 at 50% and 75% of iterations, for all conditions.** PESG uses `update_regularizer(decay_factor=10)`, which also moves the anchor to the current weights (the "reference-point updates"). Adam's lr is divided manually so both have the same schedule shape. A warning prints if `update_regularizer` doesn't exist in LibAUC 2.0.1.
- `compute_loss` hides the logit-vs-sigmoid difference so there's literally one training loop for every condition.
- All values are starting points, to be tuned.

### Piece 5: Training loop (`train`)
- **Counts iterations, not epochs** (`--iters`, default 4000 ≈ 11 passes over the training set with random batches). DualSampler changes the length of an epoch, so iterations keep training length equal. `endless()` just restarts the loader (with a new shuffle) when a pass ends.
- Each iteration: get batch → model → loss → backward → optimizer step.
- **Every 200 iterations** (`--eval_every`): score the full validation set, compute val AUROC, and if it's the best so far, save `best.pt`. This is "the checkpoint with the highest validation AUROC" from the methodology. The test set is never touched during training.
- Logs iteration, average training loss, val AUROC, learning rate, and time to `log.csv` (and prints it), so we can see whether it's learning and plot training curves later.
- `set_seed` fixes Python, NumPy, and PyTorch randomness for reproducibility.
- No mixed precision (faster, but could clash with PESG's custom update); can add later if speed matters.

### Piece 6: Saving predictions (`save_predictions`)
- Reloads `best.pt` and scores **val and test**, writing `predictions.csv` (image, patient, target, diagnosis, split, score).
- Val scores are saved because the evaluation script picks the threshold (90% sensitivity) on validation. Patient and diagnosis are kept for the patient-level bootstrap and the pilot check.
- The evaluation script works from this file only, so metrics can be recomputed without retraining.

### Piece 7: Flags + Slurm
- Flags: `--loss bce|aucm`, `--sampler random|dual`, `--init`, `--seed`, `--iters`, `--eval_every`, `--batch_size`, `--lr` (defaults to 1e-4 for BCE, 0.1 for AUCM), `--r`, `--weight_decay`, `--margin`, `--epoch_decay`, plus paths.
- Each run saves `config.json` with every setting, so any result can be traced back to exactly how it was made.
- Each run's folder: `runs/<name>/` with `config.json`, `log.csv`, `best.pt`, `predictions.csv`.

| Slurm file | What it does |
|---|---|
| `train_smoke.slurm` | Quick test: 40 iterations of BCE and AUCM from ImageNet. Only checks that everything runs; the numbers mean nothing. |
| `train_ce.slurm` | CE pretraining: ImageNet → BCE + Adam, random batches, 4000 iterations → `runs/ce_pretrain/best.pt`. |
| `train_conditions.slurm` | Job array of 3 (BCE, BCE + sampler, AUCM), run in parallel, each starting from the CE checkpoint for 4000 iterations → `runs/<condition>_seed<N>/`. Seed via `sbatch --export=ALL,SEED=1 ...`. |

GPU jobs use `--partition=gpu --gres=gpu:1` (one GPU each).

### Order to run
1. Upload `train.py` and the three `.slurm` files to Grace `scripts/`.
2. Pre-download the ImageNet weights on the login node (compute nodes may not have internet).
3. `sbatch train_smoke.slurm` → check it runs end to end.
4. `sbatch train_ce.slurm` → shared checkpoint.
5. `sbatch train_conditions.slurm` (seed 0), later seeds 1 and 2.

---

## Part 6 — Smoke Test (2026-11-23)

`train_smoke.slurm`: 40 iterations each, from ImageNet, DualSampler. Ran on an A100-PCIE-40GB.
- BCE: finished end to end; val AUROC 0.862 → 0.864.
- AUCM: trained and evaluated; PESG's `update_regularizer` works in LibAUC 2.0.1 (printed "Reducing learning rate" + "Updating regularizer" at T=20 and T=30). Val AUROC 0.436 → 0.451 (below random). Expected-ish: started from ImageNet instead of the CE checkpoint, with only 20 iterations at lr 0.1. **Watch in the real runs:** AUCM val AUROC should start near the CE checkpoint's and hold or improve; a drop toward 0.5 means lr 0.1 is too high for fine-tuning.
- Fix: added `weights_only=True` to `torch.load` (silences a PyTorch FutureWarning).
- Login-node lesson: always `module load` **before** `source venv/bin/activate`; loading after activation puts Grace's Python in front of the venv's.

---

## Part 7 — CE Pretraining (2026-11-23)

`train_ce.slurm`: ImageNet → BCE + Adam, random batches, 4000 iterations, A100, ~10 min.
- **Best val AUROC 0.8968 at iteration 1800** → `runs/ce_pretrain/best.pt` (the shared starting point for all three conditions).
- After 1800, val AUROC slowly fell to ~0.872 while training loss kept dropping (to ~0.04): **overfitting**. Saving the best checkpoint (not the last) is what protects against this.
- Expect the BCE fine-tuning condition to start at this peak and possibly overfit further; checkpoint selection handles it.
- Pipeline recap: `train_ce` creates the starting point; `train_conditions` fine-tunes it three ways (same `train.py`, just with `--init`). The baseline is the BCE condition, not `train_ce`.

---

## Part 8 — First Fine-Tuning Results, seed 0, default settings (2026-11-23)

`train_conditions.slurm`, all from the CE checkpoint (val AUROC 0.897), 4000 iterations, T4 GPUs, ~42–45 min each.

| Condition | Best val AUROC (iter) | Val AUROC, iters 200–1800 | After lr drop (2000+) | Final val | Final train loss |
|---|---|---|---|---|---|
| BCE (random) | 0.886 (2400) | 0.84–0.88 | recovers to 0.886, eases | 0.869 | 0.027 |
| BCE + sampler | 0.889 (800) | 0.86–0.89 | falls | 0.810 | 0.006 |
| AUCM (+ sampler) | 0.883 (400) | 0.85–0.88 | falls | 0.791 | 0.003 |

**Findings:**
1. **No condition beat the starting checkpoint (0.897).** Differences between conditions (0.006) are well inside the noise: val AUROC jumps ±0.02 between checks even at constant lr (only 87 val melanomas). No winner yet.
2. **Both DualSampler conditions overfit severely; plain BCE doesn't.** Training loss → ~0 while val drops 0.07–0.09. At r = 0.5, 4000 iters × 32 melanomas = 128,000 views of 408 images (~300 each) → memorization.
3. **The sampler, not AUCM, drives the drop:** BCE + sampler collapses too. This is exactly what the BCE + sampler control was for.
4. **Collapse starts at the first lr drop (iter 2000).** High lr = big, noisy steps that make memorizing hard; small steps let the model fit the repeated melanomas precisely.
5. **AUCM's lr = 0.1 was fine** for fine-tuning (held 0.85–0.88 in phase 1). The smoke test's 0.45 was from starting at ImageNet.

**Reportable now:** "With default settings, all three conditions reached similar validation AUROC (~0.88–0.89). Both oversampled conditions overfit severely once the learning rate dropped, showing that oversampling, not the AUC loss, drove the degradation."

**Fixes (tuning; apply equally to all conditions, choose on validation):** lower r (0.1–0.2), fewer fine-tuning iterations (1000–1500), more weight decay (1e-4).

**Next:** (1) evaluation script → test metrics + CIs for these runs; (2) small equal tuning round, e.g. r ∈ {0.5, 0.2} × iters ∈ {1000, 4000}; (3) seeds 1 and 2 for final settings.

**Thesis link:** repeated exposure → memorization; most dangerous on the least reliable labels.

---

## Part 9 — Tuning Round (submitted 2026-11-29)

**Why:** the seed-0 defaults handicapped the sampler conditions. At r = 0.5 the same 408 training melanomas filled half of every batch, so each was seen ~300 times over 4000 iterations → memorization (train loss → ~0, val AUROC fell to 0.79–0.81), worst after the lr drop at iter 2000. Most peaks came early, so training was also too long. "They all ended similarly" mostly reflected the settings, not the methods.

| r | Melanomas per batch (of 64) | Views per melanoma over 4000 iters |
|---|---|---|
| 0.5 | 32 | ~300 |
| 0.2 | ~13 | ~125 |
| random | ~1 | ~11 |

**What changes (`scripts/tune.slurm`, array of 9; 4 tries per condition, 1 already done):**

| Condition | Knobs tried | Already done |
|---|---|---|
| BCE | iters {1000, 4000} × lr {1e-4, 3e-5} | 4000, 1e-4 (`runs/bce_seed0`) |
| BCE + sampler | iters {1000, 4000} × r {0.5, 0.2} | 4000, 0.5 (`runs/bce_sampler_seed0`) |
| AUCM | iters {1000, 4000} × r {0.5, 0.2} | 4000, 0.5 (`runs/aucm_seed0`) |

- Lower r → each melanoma repeats less, still guaranteeing melanomas in every batch (AUCM needs pairs).
- Fewer iterations → stop near where peaks happened (lr drops move to iters 500 and 750).
- BCE doesn't use r, so it gets the same number of tries on its own most relevant knob (a gentler lr).
- 1000-iteration runs check val every 100 iterations (10 checks); 4000-iteration runs every 200.
- Unchanged: model, data, split, CE starting checkpoint, preprocessing, weight decay, seed 0.
- Outputs: `runs/tune/<name>_seed0/`.

**Rules:** same number of tries per condition; each condition's best config chosen by **validation** AUROC; test looked at once, only for the three winners. If they still tie after tuning, that's a real finding (AUC loss adds little on top of a strong CE model here). Don't keep tweaking until AUCM wins.

---

## Part 10 — Evaluation Script (`scripts/evaluate.py`, written 2026-11-29)

Runs on CPU from the `predictions.csv` files (no retraining, ~1 min). Usage: `python evaluate.py --run name=<run dir> ... --ref <name> --out <dir>`.

**Piece 1, load:** lines up every run's val/test scores by image name, so all methods are scored on exactly the same images (errors if they don't match).

**Piece 2, ranking metrics** (no threshold):
- AUROC: chance a random melanoma outranks a random benign.
- AUPRC (average precision): random baseline ≈ melanoma rate (~0.018), not 0.5.
- pAUC@0.1: AUROC restricted to FPR ≤ 10%, standardized (McClish: 0.5 = random, 1 = perfect).

**Piece 3, threshold metrics:** on validation, find the **highest** threshold that still catches ≥90% of melanomas (fewest false alarms meeting the target). E.g., 87 val melanomas → must catch ⌈0.9 × 87⌉ = 79 → threshold = the 79th-highest melanoma score. Apply it unchanged to test → TP/FP/FN/TN, sensitivity, specificity, precision, F1. Never chosen on test, so test sensitivity may not be exactly 90%; that's the honest number.

**Piece 4, patient-level bootstrap:**
- Only 89 test melanomas, so one number is shaky. Simulate slightly different test sets: draw the 307 test patients with replacement (each brings all their images), recompute metrics, repeat 1,000 times; middle 95% = 95% CI. Resampled sets without a melanoma are skipped.
- **Paired differences:** every run uses the same 1,000 resampled sets; CI of (run − reference) per set. Above 0 → better, below 0 → worse, includes 0 → inconclusive (the methodology's success rule). Pairing cancels out resamples that are easy or hard for every model.

**Piece 5, pilot check:** diagnoses of the top 5% highest-scoring benign test images (~240 "hard negatives") vs. all benign. If "unknown" is over-represented at the top, unreliable labels concentrate among hard negatives → early evidence for the thesis idea.

**Piece 6, output:** `results.csv` (metrics + CIs per run), `differences.csv` (vs. reference, with verdict), `pilot_diagnoses.csv`.

**When to run:** once, after tuning, on the CE checkpoint + each condition's tuning winner (chosen on validation). Not on the untuned runs; that would be looking at test before tuning is finished.

---

## Part 11 — Tuning Results, seed 0 (2026-11-29)

Best val AUROC (iteration) per try; ⭐ = condition's winner, chosen on validation.

| Condition | 1000 iters | 1000 iters | 4000 iters | 4000 iters |
|---|---|---|---|---|
| BCE | lr 1e-4: 0.882 (300) | **lr 3e-5: 0.896 (200)** ⭐ | lr 3e-5: 0.896 (200) | lr 1e-4: 0.886 (2400) |
| BCE + sampler | **r 0.5: 0.893 (100)** ⭐ | r 0.2: 0.889 (100) | r 0.2: 0.881 (800) | r 0.5: 0.889 (800) |
| AUCM | r 0.5: 0.883 (100) | **r 0.2: 0.897 (100)** ⭐ | r 0.2: 0.887 (200) | r 0.5: 0.883 (400) |

Winners: `runs/tune/bce_it1000_lr3e-5_seed0`, `runs/tune/bce_sampler_it1000_r0.5_seed0`, `runs/tune/aucm_it1000_r0.2_seed0`.

**Takeaways:**
1. Shorter and gentler won everywhere (all winners are 1000-iteration runs; BCE's winner used the lower lr). Matches the overfitting diagnosis.
2. Every winner peaked at iteration 100–200, so the best checkpoints are barely changed from the CE start (0.897); all winners are 0.893–0.897. Honest reading: under this setup, fine-tuning doesn't improve on the CE model; checkpoint selection keeps the least-drifted version. A legitimate finding.
3. The two BCE lr 3e-5 runs gave the identical 0.8962 (same seed + lr → same path until the first lr drop): training is reproducible.
4. r = 0.2 helped AUCM but not BCE + sampler. Likely noise at these differences.

**Evaluate once on test:** CE checkpoint + the three winners, `--ref bce`, output `results/seed0/`.

---

## Part 12 — Plan to Strengthen the Comparison (spring)

Context: after tuning, no clear AUCM winner. Fine for the thesis (baselines just need to be honest and controlled; the contribution is the noise-robust pAUC), but the setup can barely detect differences: strong CE start already at its peak, only 89 test melanomas, one seed.

Ordered by expected value:
1. **Ask Prof. Yang for the AUCM recipe** (margin, lr, epoch_decay, CE pretraining length); match LibAUC's melanoma notebook 08 more closely.
2. **Fine-tune from an earlier CE checkpoint** (~iter 600–1000) so methods have room to improve. Same for all conditions.
3. **5-fold cross-validation instead of one test set:** each fifth of patients takes a turn as test → all 584 melanomas used for testing → much narrower CIs. Modest change to the split script (same chunking idea).
4. **More seeds (3–5).** Cheap.
5. **Larger images (384 vs. 224):** fine detail matters for melanoma; slower; needs a new resize job.
6. **More regularization** if overfitting persists (higher weight decay, stronger augmentation).

Then the thesis method: regular pAUC baseline → noise-robust pAUC → controlled noise test (5/10/20%).

Suggested order: 1 → 2 → 4, then 3 before final thesis numbers, 5 if time allows.

How to phrase it to Prof. Yang: "In my initial setup, AUCM fine-tuning performed comparably to BCE. All methods were near the strong cross-entropy starting point, and the small test set limits what differences can be detected. I plan to test this further with more seeds and an earlier starting checkpoint."

---

## Part 13 — Test Results, seed 0 (2026-11-29)

`evaluate.py` on the CE checkpoint + the three tuning winners, `--ref bce`, saved to `results/seed0/`. All sanity checks passed (split counts, TP+FN = 89, totals = 4967, CIs contain point estimates, benign diagnosis mix matches dataset).

| Model | AUROC [95% CI] | AUPRC [95% CI] | pAUC@0.1 [95% CI] | Sens | Spec | Prec | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|---|
| CE checkpoint | 0.890 [0.850, 0.923] | 0.248 [0.139, 0.385] | 0.722 [0.666, 0.775] | 0.876 | 0.690 | 0.049 | 78 | 1514 | 11 |
| BCE | 0.928 [0.902, 0.949] | 0.262 [0.163, 0.400] | 0.754 [0.699, 0.809] | 0.966 | 0.691 | 0.054 | 86 | 1506 | 3 |
| BCE + sampler | 0.926 [0.900, 0.950] | 0.273 [0.171, 0.384] | 0.760 [0.704, 0.814] | 0.978 | 0.688 | 0.054 | 87 | 1520 | 2 |
| AUCM | 0.922 [0.893, 0.945] | 0.270 [0.167, 0.405] | 0.751 [0.698, 0.804] | 0.989 | 0.643 | 0.048 | 88 | 1741 | 1 |

Paired differences vs. BCE (test):
| Model | AUROC diff [CI] | AUPRC diff [CI] | pAUC diff [CI] |
|---|---|---|---|
| CE | −0.038 [−0.059, −0.020] **worse** | −0.014 [−0.052, +0.023] inconclusive | −0.033 [−0.060, −0.009] **worse** |
| BCE + sampler | −0.002 [−0.016, +0.012] inconclusive | +0.011 [−0.043, +0.054] inconclusive | +0.006 [−0.021, +0.031] inconclusive |
| AUCM | −0.006 [−0.017, +0.004] inconclusive | +0.008 [−0.029, +0.048] inconclusive | −0.003 [−0.027, +0.016] inconclusive |

**Findings:**
1. **Fine-tuning beat the CE checkpoint on test** (+0.03–0.04 AUROC, CI excludes 0). **Correction to Part 11:** validation suggested fine-tuning didn't improve on CE (0.897 vs. 0.896); test says it did. Likely CE's 0.897 was a lucky peak (best of 20 noisy checks). Caveats: one seed; the bootstrap covers test-set noise only, not training randomness. Shows how much val and test can disagree with <90 melanomas each.
2. **No winner among BCE, BCE + sampler, AUCM:** all differences inconclusive (AUROC within ±0.017). Honest baseline result.
3. **Imbalance trap in real numbers:** at the val-chosen 90%-sensitivity threshold, test sensitivity was 97–99% (higher than targeted; the threshold rests on one val score, so it's noisy), but specificity only 64–69% → ~1,500 false alarms for ~87 caught melanomas, precision ~5%. AUCM's 88/89 isn't "better," just a different operating point (more FPs).
4. **Pilot check does NOT support the thesis motivation (with this proxy):** top 5% benign (244 images) are 78–84% "unknown" vs. 82.2% of all benign; nevus 14–20% vs. 17.1%. Hard negatives mirror the overall mix.
   - "Unknown" diagnosis may not mean "not biopsy-confirmed." Check whether the full ISIC archive metadata records how each diagnosis was confirmed (biopsy / expert consensus / follow-up); that would be a better proxy.
   - The controlled noise test still works (doesn't rely on knowing which real labels are wrong), but "this dataset's hard negatives are especially noisy" now has no evidence.
   - Raise with Prof. Yang before committing; the within-patient idea may become the stronger option.

---

## Part 14 — Evaluation Concepts, Explained (2026-11-29)

**What the evaluation script does:** it doesn't run any model; it grades each model's saved test scores against the true labels.

**Two kinds of metrics:**
- **AUROC, AUPRC, pAUC: no threshold.** They grade the ranking over all test images, equivalent to summarizing every possible threshold. Test AUROC 0.928 = BCE ranks the melanoma higher in 92.8% of (melanoma, benign) test pairs. AUPRC 0.26 ≈ 14× random (0.018).
- **Sensitivity, specificity, precision, F1: one threshold**, picked on validation (highest threshold catching ≥90% of val melanomas), frozen, then applied to test. **Each model gets its own threshold** (same rule, different number, because score scales differ): CE 0.007, BCE 0.005, BCE + sampler 0.041, AUCM 0.029. Sampler models' thresholds are higher because they saw many melanomas in training, so their scores run higher. Test sensitivity isn't exactly 90% because test has a different 89 melanomas.
- Worked example (BCE on test): 86 caught, 3 missed, 1,506 false alarms, 3,372 correctly cleared → sensitivity 86/89 = 97%, specificity 3,372/4,878 = 69%, precision 86/1,592 = 5%.

**Confidence intervals:** answer "with a different group of test patients, how much could this number change?" BCE AUROC 0.928 [0.902, 0.949] = the range where the true AUROC most likely sits (95% of such intervals would contain it).
- Wide = uncertain (AUPRC [0.163, 0.400]); narrow = precise (AUROC [0.902, 0.949]).
- Compare models with the **paired difference** CI, not overlap: includes 0 → inconclusive; entirely above or below 0 → real difference.
- Limit: CIs cover only *which patients* ended up in test, not training randomness (seeds). Seeds 1 and 2 cover that.

**Validation vs. test:**
| Split | Used for | Model learned from it? |
|---|---|---|
| Train (23,190) | learning weights | yes |
| Validation (4,969) | best checkpoint, tuning winners, threshold | no, but our choices were based on it → slightly optimistic |
| Test (4,967) | final grade, once | no, and no choices based on it → honest |
Report phrasing: "validation AUROC was used for selection; we report test AUROC."

**Scoring test ≠ leakage.** Training = image → prediction → loss → weights change. Test = image → prediction → stop (frozen model, no loss, no update). Leakage = test information influencing the model or our decisions. Guards: test images never in training batches; patient-level split; checkpoints, tuning winners, and threshold all picked on validation; test looked at once, after everything was locked. **Going forward:** if we change the setup because of these test results, the next test numbers aren't fully clean → use cross-validation or keep decisions on validation.

---

## Part 15 — Report Handoff (start 2026-11-30)

**December goal:** about half the thesis = chapters through the methodology, plus experiments started (done). No more scripts are needed for December.

**Optional extras (not required):** a figures script (ROC/PR curves for the four models + val-AUROC training curves showing overfitting); seeds 1 and 2 for the three winners (small Slurm edit, ~1 hr GPU; could run while writing).

**Sections and where their content lives:**
| Section | Source |
|---|---|
| Introduction + background | preliminary report (`report.tex` / Overleaf); expand background and related work |
| Dataset | report + split table (Part 3) |
| Methodology | **update first; changed most.** Parts 1, 3, 5, 9, 10 |
| Preliminary results | Parts 8, 11, 13 (test table, overfitting finding, pilot check) |
| Problem statement + next steps | Parts 2, 12, 13 (frame the novel direction as pending Prof. Yang, given the pilot result) |

**Methodology: what changed from the preliminary report:**
- Images resized once to 256×256, randomly cropped to 224 in training (center-cropped for eval); report currently says "resized to 224×224."
- Augmentation specifics: flips (horizontal + vertical), ±15° rotation, color jitter 0.1, ImageNet normalization.
- Real split numbers (70/15/15; 89 test melanomas, 307 test patients).
- CE pretraining: ImageNet → BCE + Adam, random batches, 4000 iterations, best val checkpoint (iter 1800).
- Fine-tuning counted in iterations; lr ÷10 at 50% and 75%; val checked every 100–200 iterations; best checkpoint by val AUROC.
- Hyperparameters: BCE lr 1e-4 / 3e-5 (Adam); AUCM lr 0.1, margin 1.0, epoch_decay 0.003, imratio = r (PESG); weight decay 1e-5; batch 64.
- Tuning round: 4 tries per condition (iters {1000, 4000} × lr or r), winners chosen on validation. Winners: BCE 1000 iters lr 3e-5; BCE + sampler 1000 iters r 0.5; AUCM 1000 iters r 0.2.
- Evaluation: threshold = highest reaching 90% val sensitivity; 1,000 patient-level bootstrap resamples; paired differences vs. BCE; pilot check on top 5% benign.
- So far: one seed (methodology promised 3) → say so, or run seeds 1 and 2.
- LibAUC 2.0.1, PyTorch 2.5.1, Grace (A100 / T4 GPUs).

**Open items:** Prof. Yang's input on the thesis direction (mention the pilot result); check whether ISIC metadata records how diagnoses were confirmed; the small report fix above.

---

## Part 16 — Other Things Worth Keeping

### Prof. Yang's feedback (2026-11-18)
- "Start doing experiments and get some results by December."
- "A thesis is not a course project report; it has to address a problem not addressed or not addressed well before. It has to contain some novel components."
- On Shan's thesis: its contributions were **a dataset and an evaluation method**. Novelty doesn't have to be a new algorithm.
- Why the original plan wasn't enough: BCE vs. AUCM on melanoma is close to what his group already did (ICCV 2021; LibAUC notebook 08). It's now the **baseline stage**, not the contribution.
- A progress email (no results) was drafted on 2026-11-23.

### The other thesis idea: patient-aware AUC (backup, may become stronger after the pilot result)
- Most melanoma patients (427 of 428) also have benign lesions, and dermatologists look for the "ugly duckling": the lesion that stands out *on that patient*.
- Standard AUROC compares lesions across different patients (Patient B's naturally dark mole vs. Patient A's melanoma). Within-patient AUC asks: is this the most suspicious lesion *on this person*?
- Novel parts: (1) a **within-patient AUC metric** (evaluation contribution, like Shan's; cheap, works on existing `predictions.csv`); (2) a **within-patient ranking loss** (needs a sampler that groups a patient's lesions in a batch).
- Caveat: only ~430 patients have both a melanoma and a benign lesion, so the training signal is limited. The ugly-duckling idea has been used before (some Kaggle winners used patient context), so check the literature.

| | Noise-robust pAUC | Patient-aware AUC |
|---|---|---|
| Coding | easier (modify LibAUC pAUC hard-negative selection) | harder for training (new sampler + loss); metric is easy |
| Proving it | harder (needs the controlled noise test) | evaluation half is a quick, safe contribution |

### Iterations vs. epochs, with numbers
- Iteration = one batch of 64 → one weight update. Epoch = one pass over the training set.
- Random batches: 23,190 ÷ 64 ≈ **362 iterations per epoch**.
- DualSampler (r = 0.5): uses each benign once and fills the other half with repeated melanomas: ~22,782 benign + ~22,782 melanoma slots ≈ 45,564 images ≈ **~712 iterations per epoch** (approximate; depends on LibAUC's implementation).
- "10 epochs" would give BCE ~3,620 updates and AUCM ~7,120. Counting iterations gives every condition the same number of updates.

### Validation inside a run vs. between runs
- **Inside a run (automatic):** every 100–200 iterations, check val AUROC and keep the best snapshot. Handles *when to stop*.
- **Between runs (tuning):** separate runs with different settings, best chosen on val, same number of tries per condition.
- **Test:** once, at the end, never used to change anything.

### Run times observed
- Resize 33k images: CPU job, minutes.
- CE pretraining (4000 iters): ~10 min on A100.
- Fine-tuning (4000 iters): ~42–45 min on T4 (`t001`/`t002` nodes); 1000 iters ≈ 10–15 min.
- Evaluation: ~1 min on the login node (CPU).
- Queue waits vary; submit early.

### Files
**Local (`scripts/`):** `resize_images.py/.slurm`, `make_split.py/.slurm`, `check_env.py`, `train.py`, `train_smoke.slurm`, `train_ce.slurm`, `train_conditions.slurm`, `tune.slurm`, `evaluate.py`.

**Grace (`/scratch/group/optmai/kademertins/melanoma/`):**
- `jpeg/train/` (originals), `jpeg_256/train/` (resized), `train.csv`, `split.csv`, `venv/`, `scripts/` (also holds the `.out` logs)
- `runs/ce_pretrain/`, `runs/{bce,bce_sampler,aucm}_seed0/` (first defaults), `runs/tune/<name>_seed0/` (tuning), `runs/smoke_*/`
- each run folder: `config.json`, `log.csv`, `best.pt`, `predictions.csv`
- `results/seed0/`: `results.csv`, `differences.csv`, `pilot_diagnoses.csv`

### Grace how-to
- **Connect:** the HPRC OnDemand portal (portal-grace.hprc.tamu.edu). It has a shell and a **Files** page with Upload. Plain SSH is `ssh kademertins@grace.hprc.tamu.edu` (not `hprc.tamu.edu`); off campus, connect to the TAMU VPN first.
- **Session setup, in this order:** `module load GCCcore/12.3.0 Python/3.11.3`, then `source /scratch/group/optmai/kademertins/melanoma/venv/bin/activate`. Check with `which python` (should be inside `venv/`).
- **Install packages:** with `(venv)` active, `pip install --no-cache-dir <pkg>` (keeps big downloads out of the small home quota). Test with `python -c "import <pkg>"` (import names: `PIL` for pillow, `sklearn` for scikit-learn). The pip "new release" notice is optional.
- **Paste commands one per line** (multi-line pastes can merge into one line), or join them with `&&`.
- **Jobs:** `sbatch file.slurm` (submit), `squeue -u $USER` (PD = waiting, R = running, gone = done), `scancel <JOBID>` (cancel; if you submit twice, cancel the higher ID, since both write to the same folder).
- **Logs:** `#SBATCH --output=name_%j.out` (`%j` = job ID; arrays use `name_%A_%a.out`). `cat name_*.out` / `tail -5 name_*.out` (`*` = any job ID). Summaries: `grep -H "best val AUROC" tune_*.out`.
- **Compute nodes may lack internet:** install packages and pre-download weights on the login node.
- Re-uploading a script while a job runs is safe (the job already loaded the old version).

---

## Part 17 — Cross-Validation, Earlier Checkpoint, and Local Minima (2026-12-01)

### Cross-validation (planned option)
- Split the patients into 5 groups (still patient-grouped and stratified). Run the experiment 5 times; each round, one group is the test set and the rest are training (with part held out as validation).
- All 584 melanomas get tested (~117 per round) instead of 89 → tighter confidence ranges; the final result averages 5 rounds, so one lucky/unlucky split can't decide it.
- **A brand-new model is trained every round** (no memory of earlier rounds); each model is only tested on patients it never trained on → no leakage, even though a patient is in training in other rounds.
- ⚠️ **Catch specific to this setup: the CE starting checkpoint must also be retrained in every round.** The current `runs/ce_pretrain/best.pt` was trained on the current training set, which includes patients who would be test patients in some rounds. Reusing it = leakage. Each round needs its own pretraining → fine-tuning → testing (~5× the training; pretraining took ~10 min on an A100).

### Why an earlier checkpoint
- Training = walking downhill toward the best model. CE pretraining already reached the bottom (val peak at iter 1800), so fine-tuning had nowhere to go: each method took a few steps, validation got worse, and the kept checkpoint (iter 100–200) was basically the starting model. All three "results" were the same model, barely touched → ties.
- From a partly trained checkpoint (e.g., iter ~600), each method does real learning, and each loss pulls the model its own way (BCE: get each image's label right; AUCM: push melanoma scores above benign scores). The final models then reflect each method's influence.
- Not from scratch: AUCM from ImageNet collapsed (0.45 in the smoke test). Partway down is the compromise.

### Small test set, in plain terms
- BCE's test AUROC 0.928 could have been ~0.90–0.95 with a different group of test patients (that's the ±0.02 wobble). The gaps between methods (0.002–0.006) are much smaller than the wobble → can't tell real differences from luck → "inconclusive." More test melanomas (cross-validation) shrink the wobble.

### Is the model stuck in a local minimum? Probably not.
- A stuck model would stop improving on the training data. Instead, training loss kept dropping (AUCM 0.05 → 0.003) while validation got worse → **overfitting** (memorizing training images), not being stuck.
- With large modern networks, bad local minima are rarely the main problem; overfitting and noise usually matter more.
- Attention (transformers) solved a different problem: remembering earlier parts of long sequences. Things that help avoid getting stuck: mini-batch randomness, momentum/Adam, shortcut connections (DenseNet's dense connections, already in this model).

---

## Part 18 — How AUCM Works: Pairwise Loss, the Derivation, and PESG (2026-12-01)

### Pointwise vs. pairwise loss
- **Pointwise (BCE):** grade each image alone ("is this score near its label, 1 or 0?"). With 98% benign, 98% of the grades are about benign images, so melanomas barely affect the loss.
- **Pairwise (AUCM):** grade melanoma–benign pairs ("is the melanoma scored higher?"). Only the order matters.
- **Why pairs here:** (1) AUROC *is* the fraction of correctly ordered pairs, so train on what you're judged by. A model can have "wrong" absolute scores but a perfect order (melanoma 0.30, benign 0.05 and 0.02: BCE penalizes it heavily, AUROC = 1.0). (2) Every pair contains exactly one melanoma, so melanomas appear in 100% of the grades; imbalance is handled automatically.
- **The catch:** 408 × 22,782 ≈ 9 million training pairs (19 million in the full dataset), too many per step.

### Two separate problems, two separate fixes
| Problem | Fix |
|---|---|
| AUROC has no slope (it counts right/wrong pairs: nudging a score usually changes nothing, then it jumps) | swap in a smooth penalty: the squared shortfall D² |
| Millions of pairs (too slow) | the rewrite below: same loss from class averages only ("skip the pairs") |
- The slow "average D² over all pairs" version is already differentiable; the rewrite makes it **fast** and lets it be estimated from one batch.

### Why squared
1. Makes every shortfall positive (no cancelling).
2. Accentuates big mistakes (0.1 → 0.01, 0.5 → 0.25, 0.9 → 0.81).
3. Smooth everywhere (no corner like |x|).
4. **Most important:** only squares split as avg(X²) = avg(X)² + spread(X), which is what allows skipping the pairs.
- Downside: the plain square also punishes correctly ranked pairs and overreacts to outliers/noisy labels. AUC-**Margin** (Yuan et al., "*Robust* Deep AUC Maximization") only penalizes the gap when it falls short.

### The derivation
**Setup:** P = melanoma score, N = benign score, m = margin. Per pair, D = m − (P − N). Pairwise loss = avg(D²) over all pairs.

"Every pair" = pick a melanoma and a benign lesion at random, **independently**: with 2 melanomas and 4 benign, each of the 2 × 4 = 8 pairs has chance 1/2 × 1/4 = 1/8. This needs the **complete grid** (every melanoma paired with every benign lesion).

**Fact:** for any numbers X, avg(X²) = avg(X)² + spread(X). (X = {1, 3}: avg(X²) = 5; avg(X)² = 4; spread = 1; 4 + 1 = 5.)

1. Apply the fact to D: `avg(D²) = avg(D)² + spread(D)`
2. **Average of D:** averages split across sums; m is constant; in the full grid each melanoma (and each benign lesion) appears equally often, so the average over pairs = the class average:
   `avg(D) = m − avg(P) + avg(N) = m − (avg(P) − avg(N))` → the **gap shortfall**
3. **Spread of D:** a constant doesn't change spread; P and N are independent, so their spreads add:
   `spread(D) = spread(P − N) = spread(P) + spread(N)`
4. **Substitute:**
```
avg(D²) = (m − (avg(P) − avg(N)))²  +  spread(P)  +  spread(N)
           └─ gap shortfall² ─┘        └ mel ┘      └ benign ┘
```

**Check** (P = 0.4, 0.6; N = 0.1, 0.2, 0.2, 0.3; m = 1):
- D for all 8 pairs: 0.7, 0.8, 0.8, 0.9 (M = 0.4) and 0.5, 0.6, 0.6, 0.7 (M = 0.6). avg(D) = 5.6 / 8 = 0.70 = 1 − (0.5 − 0.2) ✓
- avg(D²) = (0.49 + 0.64 + 0.64 + 0.81 + 0.25 + 0.36 + 0.36 + 0.49) / 8 = 4.04 / 8 = **0.505**
- Formula: 0.70² + 0.010 + 0.005 = **0.505** ✓

### From the formula to AUCM's helpers
- **Spread → a and b:** spread(P) is the smallest value of avg((P − a)²) over all a, reached when a = the average. So AUCM *learns* a (and b for benign) by minimizing, instead of using a noisy batch average; a and b settle at the class averages.
- **Gap² → α:** for any x, the largest value of 2αx − α² is x², reached at α = x. So AUCM writes the squared gap shortfall as "maximize over α": the referee going uphill, settling at the shortfall.

### What "stochastic algorithm" means
- Training repeats: new weights = old weights − (learning rate × gradient).
- **Full gradient descent:** gradient from all 23,190 images each step (exact, very expensive). **Stochastic:** from one random batch of 64 (~362× cheaper, a noisy estimate that's right on average). Like a poll: a random sample is slightly off but right on average and cheap to repeat. 4,000 steps × 64 ≈ 11 passes; full gradient descent would get only 11 steps for the same work. The noise also helps avoid shallow dips.
- SGD, Adam, and PESG are all stochastic algorithms (rules for updating from one batch).
- **Why AUCM needs PESG specifically:** (1) min–max: weights, a, b go downhill while α goes uphill; Adam can't do that. (2) AUCM's goals are about whole-class averages, and naive batch averages can be off in a consistent direction (not just randomly); learning a, b, α across batches fixes that, so noisy batches still add up to the right answer.

### The whole chain
AUROC is about pairs → want a pairwise loss → millions of pairs → the squared pairwise loss = gap² + spreads (needs only averages) → a, b, α turn it into a min–max form → PESG optimizes it one batch at a time.
