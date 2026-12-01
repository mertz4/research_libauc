#!/bin/bash
#SBATCH --job-name=smoke
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --output=smoke_%j.out

# Quick test: 40 iterations each of BCE and AUCM (both with DualSampler) from
# ImageNet weights. Only checks that everything runs end to end; the numbers
# mean nothing.

module load GCCcore/12.3.0 Python/3.11.3
source /scratch/group/optmai/kademertins/melanoma/venv/bin/activate

DATA=/scratch/group/optmai/kademertins/melanoma
COMMON="--split_csv $DATA/split.csv --img_dir $DATA/jpeg_256/train --iters 40 --eval_every 20"

python train.py --loss bce  --sampler dual --out_dir $DATA/runs/smoke_bce  $COMMON
python train.py --loss aucm --sampler dual --out_dir $DATA/runs/smoke_aucm $COMMON
