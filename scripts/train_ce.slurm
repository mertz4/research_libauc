#!/bin/bash
#SBATCH --job-name=ce_pretrain
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --output=ce_pretrain_%j.out

# CE pretraining: ImageNet -> BCE + Adam, random batches. The best checkpoint
# (by val AUROC) becomes the shared starting point for all three conditions.

module load GCCcore/12.3.0 Python/3.11.3
source /scratch/group/optmai/kademertins/melanoma/venv/bin/activate

DATA=/scratch/group/optmai/kademertins/melanoma

python train.py --loss bce --sampler random --seed 0 --iters 4000 \
    --split_csv $DATA/split.csv --img_dir $DATA/jpeg_256/train \
    --out_dir $DATA/runs/ce_pretrain
