"""Create the patient-grouped, label-stratified train/val/test split (~70/15/15).

Uses StratifiedGroupKFold with 20 folds (5% each): 3 folds -> test, 3 -> val,
14 -> train. Grouping on patient_id guarantees no patient is in two splits;
stratifying on target keeps the ~1.8% melanoma rate in each split.

Run once; every method reuses the saved CSV.

Usage:
    python make_split.py --csv <train.csv> --out <split.csv> [--seed 42]
"""
import argparse
import sys

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    for col in ("image_name", "patient_id", "target"):
        if col not in df.columns:
            sys.exit(f"Missing column '{col}'. Columns found: {list(df.columns)}")

    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=args.seed)
    df["fold"] = -1
    for fold, (_, idx) in enumerate(sgkf.split(df, df["target"], groups=df["patient_id"])):
        df.loc[df.index[idx], "fold"] = fold

    df["split"] = "train"
    df.loc[df["fold"].isin([0, 1, 2]), "split"] = "test"
    df.loc[df["fold"].isin([3, 4, 5]), "split"] = "val"

    # --- Checks ---
    # 1. Every image assigned
    assert (df["fold"] >= 0).all(), "Some images were not assigned a fold"
    # 2. No patient in more than one split
    splits_per_patient = df.groupby("patient_id")["split"].nunique()
    assert (splits_per_patient == 1).all(), "Patient leakage: a patient appears in >1 split"

    # --- Summary table (goes in the report) ---
    summary = df.groupby("split").agg(
        images=("image_name", "size"),
        melanomas=("target", "sum"),
        patients=("patient_id", "nunique"),
    ).reindex(["train", "val", "test"])
    summary["pct_images"] = (100 * summary["images"] / len(df)).round(1)
    summary["melanoma_rate_%"] = (100 * summary["melanomas"] / summary["images"]).round(2)
    print(summary.to_string())
    print(f"\nTotal: {len(df)} images, {df['patient_id'].nunique()} patients. "
          "No patient appears in more than one split.")

    cols = [c for c in ("image_name", "patient_id", "target", "diagnosis", "split")
            if c in df.columns]
    df[cols].to_csv(args.out, index=False)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
