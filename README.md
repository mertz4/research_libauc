# Deep AUC Maximization for Imbalanced Melanoma Classification

Undergraduate research (Texas A&M, Department of Computer Science and Engineering, advised by Dr. Tianbao Yang) on training image classifiers for rare-disease detection with AUC-oriented losses from the [LibAUC](https://github.com/Optimization-AI/LibAUC) library.

## The question

In the SIIM-ISIC 2020 melanoma dataset, only **1.76%** of skin lesions are malignant, so a model that calls everything benign is ~98% accurate and catches no cancers. Models are usually *trained* with binary cross-entropy (BCE) but *judged* by ranking metrics like AUROC. This project asks:

> Does directly optimizing an AUC surrogate (LibAUC's AUCM loss + PESG optimizer) improve melanoma detection compared with standard BCE training, and is any gain due to the loss itself or just to oversampling melanomas?

## Experimental design

- **Data:** SIIM-ISIC 2020 training set (33,126 images, 584 melanomas, 2,056 patients), split 70/15/15 **by patient** (no patient in two splits) and stratified by label.
- **Model:** DenseNet121 (ImageNet weights), one output score, 224×224 inputs.
- **Conditions:** all start from the same cross-entropy-pretrained checkpoint and train for the same number of iterations:

  | Condition | Loss | Optimizer | Batches |
  |---|---|---|---|
  | BCE | BCE | Adam | random |
  | BCE + sampler | BCE | Adam | DualSampler (fixed melanoma fraction *r*) |
  | AUCM | AUCM | PESG | DualSampler (*r*) |

  The BCE + sampler control separates the effect of the AUC loss from the effect of oversampling.
- **Tuning:** equal budget per condition (4 configurations each), winners chosen on validation.
- **Evaluation:** test AUROC, AUPRC, and partial AUROC (FPR ≤ 0.1); sensitivity/specificity/precision/F1 at a threshold chosen on validation (90% sensitivity); 95% confidence intervals and paired comparisons from a patient-level bootstrap.

## Status

- ✅ Data preprocessing, patient-level split, training and evaluation pipeline
- ✅ CE pretraining, first fine-tuning runs, tuning round, first test results (one seed)
- ⏳ Additional seeds, the thesis's novel component, and the Undergraduate Research Scholars thesis write-up

Preliminary finding (one seed): all three fine-tuned conditions reach test AUROC ≈ 0.92–0.93 with no statistically detectable difference between them; heavy oversampling caused overfitting that was driven by the sampler, not the AUC loss.

## Repository layout

```
scripts/
  resize_images.py / .slurm    resize images once to 256x256
  make_split.py / .slurm       patient-grouped, stratified train/val/test split
  check_env.py                 verify PyTorch + LibAUC install and API
  train.py                     train one condition (flags: --loss, --sampler, --init, --seed, ...)
  train_smoke.slurm            quick end-to-end test
  train_ce.slurm               cross-entropy pretraining (shared starting checkpoint)
  train_conditions.slurm       the three conditions as a job array
  tune.slurm                   equal-budget tuning round
  evaluate.py                  test metrics, bootstrap CIs, paired differences, pilot check
experiment_notes.md            detailed log of every step, design choice, and result
libauc_study_notes.md          background notes (metrics, AUC maximization, pAUC)
thesis_outline.md              thesis structure and plan
report.tex, sections/          preliminary report (LaTeX)
```

## Running it

Experiments run on Texas A&M's Grace HPRC cluster with Slurm. Paths in the `.slurm` files point to the cluster's scratch space; change `DATA=` for another setup.

```bash
# environment (once)
module load GCCcore/12.3.0 Python/3.11.3
python -m venv venv && source venv/bin/activate
pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install --no-cache-dir libauc pillow pandas scikit-learn

# pipeline
sbatch resize_images.slurm
sbatch make_split.slurm
sbatch train_ce.slurm
sbatch train_conditions.slurm          # SEED via: sbatch --export=ALL,SEED=1 ...
python evaluate.py --run ce=runs/ce_pretrain --run bce=runs/<bce run> \
    --run aucm=runs/<aucm run> --ref bce --out results/
```

Tested with PyTorch 2.5.1 (CUDA 12.1), torchvision 0.20.1, LibAUC 2.0.1.

The dataset is not included. It's available from the [SIIM-ISIC Melanoma Classification](https://www.kaggle.com/c/siim-isic-melanoma-classification) Kaggle competition.

## References

- Z. Yuan, Y. Yan, M. Sonka, T. Yang. *Large-scale Robust Deep AUC Maximization: A New Surrogate Loss and Empirical Studies on Medical Image Classification.* ICCV 2021.
- Z. Yuan, D. Zhu, Z.-H. Qiu, G. Li, X. Wang, T. Yang. *LibAUC: A Deep Learning Library for X-Risk Optimization.* KDD 2023.
- V. Rotemberg et al. *A patient-centric dataset of images and metadata for identifying melanomas using clinical context.* Scientific Data, 2021.
