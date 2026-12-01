"""Train one condition (BCE, BCE + sampler, or AUCM) on the melanoma split.

Built piece by piece; see experiment_notes.md for the reasoning.
"""
import os

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

# ---------------------------------------------------------------------------
# Piece 1: dataset + preprocessing
# ---------------------------------------------------------------------------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

TRAIN_TF = T.Compose([
    T.RandomCrop(224),             # random framing from the 256x256 image
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),        # lesions have no "right way up"
    T.RandomRotation(15),          # small, to avoid big black corners
    T.ColorJitter(0.1, 0.1, 0.1),  # mild, so real color cues survive
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

EVAL_TF = T.Compose([
    T.CenterCrop(224),             # identical every time
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class MelanomaDataset(Dataset):
    """One split (train/val/test) of split.csv, loaded lazily from img_dir."""

    def __init__(self, split_csv, img_dir, split):
        df = pd.read_csv(split_csv)
        df = df[df["split"] == split].reset_index(drop=True)
        self.df = df
        self.img_dir = img_dir
        self.targets = df["target"].astype(float).tolist()  # DualSampler needs these
        self.transform = TRAIN_TF if split == "train" else EVAL_TF

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        path = os.path.join(self.img_dir, row["image_name"] + ".jpg")
        with Image.open(path) as img:
            x = self.transform(img.convert("RGB"))
        y = torch.tensor([self.targets[i]], dtype=torch.float32)
        return x, y


# ---------------------------------------------------------------------------
# Piece 2: model
# ---------------------------------------------------------------------------
import torch.nn as nn
from torchvision.models import densenet121, DenseNet121_Weights


def build_model(init_path=None):
    """DenseNet121 with one output (a raw logit: higher = more melanoma-like).

    init_path=None  -> start from ImageNet weights (used for CE pretraining)
    init_path=file  -> start from a saved checkpoint (the shared CE checkpoint)
    """
    # Skip the ImageNet download when a checkpoint will overwrite the weights anyway
    weights = DenseNet121_Weights.IMAGENET1K_V1 if init_path is None else None
    model = densenet121(weights=weights)
    model.classifier = nn.Linear(model.classifier.in_features, 1)  # 1024 -> 1
    if init_path is not None:
        model.load_state_dict(torch.load(init_path, map_location="cpu", weights_only=True))
    return model


# ---------------------------------------------------------------------------
# Piece 3: batch sampling
# ---------------------------------------------------------------------------
from torch.utils.data import DataLoader
from libauc.sampler import DualSampler


def build_train_loader(dataset, sampler, batch_size=64, r=0.5, num_workers=8, seed=0):
    """sampler='random' -> plain shuffle (~1.1 melanomas per batch of 64)
    sampler='dual'   -> DualSampler: fraction r of every batch is melanoma
    """
    if sampler == "random":
        g = torch.Generator().manual_seed(seed)
        return DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=g,
                          num_workers=num_workers, pin_memory=True, drop_last=True)
    if sampler == "dual":
        s = DualSampler(dataset, batch_size, labels=dataset.targets,
                        sampling_rate=r, random_seed=seed)
        return DataLoader(dataset, batch_size=batch_size, sampler=s,
                          num_workers=num_workers, pin_memory=True, drop_last=True)
    raise ValueError(f"unknown sampler: {sampler}")


def build_eval_loader(dataset, batch_size=128, num_workers=8):
    """Val/test: fixed order, no sampling tricks, every image exactly once."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=True)


# ---------------------------------------------------------------------------
# Piece 4: losses + optimizers
# ---------------------------------------------------------------------------
from libauc.losses import AUCMLoss
from libauc.optimizers import PESG


def build_loss_and_optimizer(model, loss_name, r, lr, weight_decay, margin, epoch_decay, device):
    """loss_name='bce'  -> BCEWithLogitsLoss + Adam (takes raw logits)
    loss_name='aucm' -> AUCMLoss + PESG (takes sigmoid scores in 0-1)

    Returns (compute_loss, optimizer). compute_loss(logits, y) hides the
    logit-vs-sigmoid difference so the training loop is identical for both.
    """
    if loss_name == "bce":
        loss_fn = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        def compute_loss(logits, y):
            return loss_fn(logits, y)

    elif loss_name == "aucm":
        # imratio = r: the melanoma rate the loss actually sees in each batch
        loss_fn = AUCMLoss(margin=margin, imratio=r, device=device)
        optimizer = PESG(model.parameters(), loss_fn=loss_fn, lr=lr,
                         weight_decay=weight_decay, epoch_decay=epoch_decay,
                         device=device)

        def compute_loss(logits, y):
            return loss_fn(torch.sigmoid(logits), y)

    else:
        raise ValueError(f"unknown loss: {loss_name}")

    return compute_loss, optimizer


def decay_learning_rate(optimizer, loss_name, factor=10):
    """Divide the learning rate by `factor`. Called at 50% and 75% of iterations.

    PESG: update_regularizer also moves the anchor to the current weights.
    Adam: just lower the learning rate (same schedule shape).
    """
    if loss_name == "aucm" and hasattr(optimizer, "update_regularizer"):
        optimizer.update_regularizer(decay_factor=factor)
    else:
        if loss_name == "aucm":
            print("WARNING: PESG has no update_regularizer; only lowering lr (anchor not reset)")
        for group in optimizer.param_groups:
            group["lr"] /= factor
    print(f"lr -> {[g['lr'] for g in optimizer.param_groups]}", flush=True)


# ---------------------------------------------------------------------------
# Piece 5: training loop
# ---------------------------------------------------------------------------
import json
import random
import time

import numpy as np
from sklearn.metrics import roc_auc_score


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, loader, device):
    """Return sigmoid scores (0-1) for every image in loader, in order."""
    model.eval()
    scores = []
    for x, _ in loader:
        scores.append(torch.sigmoid(model(x.to(device, non_blocking=True))).squeeze(1).cpu())
    return torch.cat(scores).numpy()


def endless(loader):
    """Yield batches forever, starting a new pass (new shuffle) when one ends.
    Lets training be counted in iterations instead of epochs."""
    while True:
        for batch in loader:
            yield batch


def train(args, model, train_loader, val_loader, val_targets, device):
    compute_loss, optimizer = build_loss_and_optimizer(
        model, args.loss, args.r, args.lr, args.weight_decay,
        args.margin, args.epoch_decay, device)

    decay_at = {int(args.iters * 0.5), int(args.iters * 0.75)}
    best_auc, best_iter = -1.0, -1
    log_rows, running_loss, t0 = [], 0.0, time.time()
    batches = endless(train_loader)

    for it in range(1, args.iters + 1):
        model.train()
        x, y = next(batches)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        loss = compute_loss(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

        if it in decay_at:
            decay_learning_rate(optimizer, args.loss)

        if it % args.eval_every == 0 or it == args.iters:
            val_auc = roc_auc_score(val_targets, predict(model, val_loader, device))
            avg_loss = running_loss / args.eval_every
            running_loss = 0.0
            improved = val_auc > best_auc
            if improved:
                best_auc, best_iter = val_auc, it
                torch.save(model.state_dict(), os.path.join(args.out_dir, "best.pt"))
            log_rows.append({"iter": it, "train_loss": avg_loss, "val_auroc": val_auc,
                             "lr": optimizer.param_groups[0]["lr"],
                             "minutes": (time.time() - t0) / 60})
            pd.DataFrame(log_rows).to_csv(os.path.join(args.out_dir, "log.csv"), index=False)
            print(f"iter {it}/{args.iters} | loss {avg_loss:.4f} | val AUROC {val_auc:.4f}"
                  f"{'  <- best' if improved else ''} | {(time.time() - t0) / 60:.1f} min",
                  flush=True)

    return best_auc, best_iter


# ---------------------------------------------------------------------------
# Piece 6: save predictions from the best checkpoint
# ---------------------------------------------------------------------------
def save_predictions(model, datasets, device, out_dir, num_workers):
    """Score val and test with best.pt and write predictions.csv.
    Val scores are saved too: the evaluation script picks the threshold there."""
    model.load_state_dict(torch.load(os.path.join(out_dir, "best.pt"), map_location=device, weights_only=True))
    frames = []
    for ds in datasets:
        df = ds.df.copy()
        df["score"] = predict(model, build_eval_loader(ds, num_workers=num_workers), device)
        frames.append(df)
    pd.concat(frames).to_csv(os.path.join(out_dir, "predictions.csv"), index=False)


# ---------------------------------------------------------------------------
# Piece 7: command-line flags
# ---------------------------------------------------------------------------
import argparse


def parse_args():
    p = argparse.ArgumentParser()
    # what to train
    p.add_argument("--loss", choices=["bce", "aucm"], required=True)
    p.add_argument("--sampler", choices=["random", "dual"], required=True)
    p.add_argument("--init", default=None, help="checkpoint to start from (default: ImageNet)")
    p.add_argument("--seed", type=int, default=0)
    # data
    p.add_argument("--split_csv", required=True)
    p.add_argument("--img_dir", required=True)
    p.add_argument("--out_dir", required=True)
    # training length (iterations, not epochs) and evaluation frequency
    p.add_argument("--iters", type=int, default=4000)
    p.add_argument("--eval_every", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=8)
    # hyperparameters (defaults: lr is set per loss below if not given)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--r", type=float, default=0.5, help="DualSampler melanoma fraction")
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--margin", type=float, default=1.0)
    p.add_argument("--epoch_decay", type=float, default=0.003)
    args = p.parse_args()
    if args.lr is None:
        args.lr = 1e-4 if args.loss == "bce" else 0.1
    return args


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)  # record exactly how this run was made
    print(json.dumps(vars(args), indent=2), flush=True)

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "", flush=True)

    train_ds = MelanomaDataset(args.split_csv, args.img_dir, "train")
    val_ds = MelanomaDataset(args.split_csv, args.img_dir, "val")
    test_ds = MelanomaDataset(args.split_csv, args.img_dir, "test")
    print(f"train {len(train_ds)} | val {len(val_ds)} | test {len(test_ds)}", flush=True)

    train_loader = build_train_loader(train_ds, args.sampler, args.batch_size, args.r,
                                      args.num_workers, args.seed)
    val_loader = build_eval_loader(val_ds, num_workers=args.num_workers)
    model = build_model(args.init).to(device)

    best_auc, best_iter = train(args, model, train_loader, val_loader, val_ds.targets, device)
    print(f"best val AUROC {best_auc:.4f} at iter {best_iter}", flush=True)

    save_predictions(model, [val_ds, test_ds], device, args.out_dir, args.num_workers)
    print(f"saved {args.out_dir}/best.pt, log.csv, predictions.csv", flush=True)


if __name__ == "__main__":
    main()
