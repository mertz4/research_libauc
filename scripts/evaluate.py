"""Evaluate trained runs from their predictions.csv files (no GPU needed).

For each run: test AUROC, AUPRC, pAUC (FPR <= 0.1), and threshold metrics at
the threshold that reaches 90% sensitivity on VALIDATION. 95% CIs come from a
patient-level bootstrap; differences vs. a reference run use a paired
bootstrap (same resampled patients for both runs). Also runs the pilot check:
which diagnoses the top-scoring benign test images have.

Usage:
    python evaluate.py --run ce=<run dir> --run bce=<run dir> ... --ref bce --out <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

# ---------------------------------------------------------------------------
# Piece 1: load predictions
# ---------------------------------------------------------------------------
def load_runs(run_args):
    """Returns (val, test): one table per split with a score column per run,
    lined up by image_name so every run is scored on exactly the same images."""
    val, test = None, None
    for item in run_args:
        name, path = item.split("=", 1)
        df = pd.read_csv(os.path.join(path, "predictions.csv"))
        for split in ("val", "test"):
            part = df[df["split"] == split][["image_name", "patient_id", "target",
                                             "diagnosis", "score"]]
            part = part.rename(columns={"score": name})
            if split == "val":
                val = part if val is None else val.merge(
                    part[["image_name", name]], on="image_name", validate="one_to_one")
            else:
                test = part if test is None else test.merge(
                    part[["image_name", name]], on="image_name", validate="one_to_one")
    return val.reset_index(drop=True), test.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Piece 2: ranking metrics (no threshold needed)
# ---------------------------------------------------------------------------
def ranking_metrics(y, s):
    return {
        "AUROC": roc_auc_score(y, s),
        "AUPRC": average_precision_score(y, s),
        # standardized partial AUROC for FPR <= 0.1 (McClish): 0.5 = random, 1 = perfect
        "pAUC@0.1": roc_auc_score(y, s, max_fpr=0.1),
    }


# ---------------------------------------------------------------------------
# Piece 3: threshold chosen on validation, applied to test
# ---------------------------------------------------------------------------
def threshold_for_sensitivity(y, s, target=0.90):
    """Highest threshold at which at least `target` of melanomas score >= it."""
    pos = np.sort(s[y == 1])[::-1]            # melanoma scores, high to low
    k = int(np.ceil(target * len(pos)))       # how many melanomas must be caught
    return pos[k - 1]


def threshold_metrics(y, s, t):
    pred = s >= t
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * prec * sens / (prec + sens) if prec and sens else np.nan
    return {"sensitivity": sens, "specificity": spec, "precision": prec, "F1": f1,
            "TP": tp, "FP": fp, "FN": fn, "TN": tn}


# ---------------------------------------------------------------------------
# Piece 4: patient-level bootstrap (CIs) and paired differences
# ---------------------------------------------------------------------------
def bootstrap_samples(test, n_boot, seed):
    """Each sample = patients drawn with replacement; all of a drawn patient's
    images come along. The SAME samples are reused for every run (paired)."""
    rng = np.random.default_rng(seed)
    groups = [idx for _, idx in test.groupby("patient_id").indices.items()]
    samples = []
    while len(samples) < n_boot:
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[p] for p in pick])
        if test["target"].values[idx].sum() > 0:   # need at least one melanoma
            samples.append(idx)
    return samples


def ci(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return lo, hi


# ---------------------------------------------------------------------------
# Piece 5: pilot check for the thesis idea
# ---------------------------------------------------------------------------
def pilot_check(test, runs, top_frac):
    """Diagnoses of the top-scoring benign test images vs. all benign images.
    If 'unknown' (not biopsy-confirmed) is over-represented at the top, the
    hard negatives are where unreliable labels concentrate."""
    benign = test[test["target"] == 0]
    rows = {"all benign": benign["diagnosis"].value_counts(normalize=True)}
    n_top = int(round(top_frac * len(benign)))
    for r in runs:
        top = benign.nlargest(n_top, r)
        rows[f"top {top_frac:.0%} benign ({r})"] = top["diagnosis"].value_counts(normalize=True)
    return (100 * pd.DataFrame(rows).fillna(0)).round(1), n_top


# ---------------------------------------------------------------------------
# Piece 6: put it together
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="append", required=True, help="name=run_dir (repeatable)")
    p.add_argument("--ref", default=None, help="run to compare the others against")
    p.add_argument("--out", required=True)
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--sens_target", type=float, default=0.90)
    p.add_argument("--top_frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    val, test = load_runs(args.run)
    runs = [item.split("=", 1)[0] for item in args.run]
    y_val, y_test = val["target"].values, test["target"].values
    print(f"val: {len(val)} images, {y_val.sum()} melanomas | "
          f"test: {len(test)} images, {y_test.sum()} melanomas, "
          f"{test['patient_id'].nunique()} patients")

    samples = bootstrap_samples(test, args.n_boot, args.seed)
    boot = {}  # run -> metric -> array over bootstrap samples
    rows = []
    for r in runs:
        s_val, s_test = val[r].values, test[r].values
        t = threshold_for_sensitivity(y_val, s_val, args.sens_target)
        point = {**ranking_metrics(y_test, s_test), **threshold_metrics(y_test, s_test, t)}

        boot[r] = {m: [] for m in ("AUROC", "AUPRC", "pAUC@0.1")}
        for idx in samples:
            for m, v in ranking_metrics(y_test[idx], s_test[idx]).items():
                boot[r][m].append(v)

        row = {"run": r, "threshold (from val)": t}
        for m in ("AUROC", "AUPRC", "pAUC@0.1"):
            lo, hi = ci(boot[r][m])
            row[m] = point[m]
            row[f"{m} 95% CI"] = f"[{lo:.3f}, {hi:.3f}]"
        for m in ("sensitivity", "specificity", "precision", "F1", "TP", "FP", "FN", "TN"):
            row[m] = point[m]
        rows.append(row)

    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(args.out, "results.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30,
                           "display.float_format", "{:.3f}".format):
        print("\n=== Test results ===")
        print(results.to_string(index=False))

    if args.ref:
        diffs = []
        for r in runs:
            if r == args.ref:
                continue
            row = {"run": r, "vs": args.ref}
            for m in ("AUROC", "AUPRC", "pAUC@0.1"):
                d = np.array(boot[r][m]) - np.array(boot[args.ref][m])
                lo, hi = ci(d)
                row[f"{m} diff"] = results.set_index("run").loc[r, m] - results.set_index("run").loc[args.ref, m]
                row[f"{m} diff 95% CI"] = f"[{lo:+.3f}, {hi:+.3f}]"
                row[f"{m} verdict"] = ("better" if lo > 0 else "worse" if hi < 0 else "inconclusive")
            diffs.append(row)
        diffs = pd.DataFrame(diffs)
        diffs.to_csv(os.path.join(args.out, "differences.csv"), index=False)
        with pd.option_context("display.width", 250, "display.max_columns", 30,
                               "display.float_format", "{:+.3f}".format):
            print(f"\n=== Paired differences vs. {args.ref} (test) ===")
            print(diffs.to_string(index=False))

    pilot, n_top = pilot_check(test, runs, args.top_frac)
    pilot.to_csv(os.path.join(args.out, "pilot_diagnoses.csv"))
    print(f"\n=== Pilot check: diagnoses (%) of the top {args.top_frac:.0%} "
          f"highest-scoring benign test images ({n_top} images) ===")
    print(pilot.to_string())
    print(f"\nSaved results.csv, {'differences.csv, ' if args.ref else ''}"
          f"pilot_diagnoses.csv to {args.out}")


if __name__ == "__main__":
    main()
