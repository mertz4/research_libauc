"""Resize SIIM-ISIC 2020 training JPEGs to 256x256 once, so training doesn't
decode full-size photos every epoch. Originals are never modified.

Usage:
    python resize_images.py --src <dir of original jpgs> --dst <output dir> [--size 256] [--workers N]
"""
import argparse
import os
import sys
from multiprocessing import Pool

from PIL import Image

SRC = DST = SIZE = None


def resize_one(name):
    out_path = os.path.join(DST, name)
    if os.path.exists(out_path):  # lets a crashed/timed-out job resume
        return "skipped"
    try:
        with Image.open(os.path.join(SRC, name)) as img:
            img = img.convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)
            img.save(out_path, quality=95)
        return "ok"
    except Exception as e:
        print(f"FAILED {name}: {e}", file=sys.stderr, flush=True)
        return "failed"


def init(src, dst, size):
    global SRC, DST, SIZE
    SRC, DST, SIZE = src, dst, size


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    args = p.parse_args()

    os.makedirs(args.dst, exist_ok=True)
    names = sorted(f for f in os.listdir(args.src) if f.lower().endswith(".jpg"))
    print(f"{len(names)} images in {args.src} -> {args.dst} at {args.size}x{args.size}, "
          f"{args.workers} workers", flush=True)

    counts = {"ok": 0, "skipped": 0, "failed": 0}
    with Pool(args.workers, initializer=init, initargs=(args.src, args.dst, args.size)) as pool:
        for i, result in enumerate(pool.imap_unordered(resize_one, names, chunksize=64), 1):
            counts[result] += 1
            if i % 2000 == 0:
                print(f"{i}/{len(names)} done", flush=True)

    n_out = len([f for f in os.listdir(args.dst) if f.lower().endswith(".jpg")])
    print(f"Finished: {counts}. Output folder now has {n_out} images.", flush=True)
    if counts["failed"] or n_out != len(names):
        sys.exit(1)


if __name__ == "__main__":
    main()
