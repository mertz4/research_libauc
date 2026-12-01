#!/bin/bash
#SBATCH --job-name=conditions
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --array=0-2
#SBATCH --output=conditions_%A_%a.out

# The three conditions, run in parallel as a job array (one GPU each).
# All start from the shared CE checkpoint and train for the same iterations.
# Seed: sbatch --export=ALL,SEED=1 train_conditions.slurm  (default 0)

module load GCCcore/12.3.0 Python/3.11.3
source /scratch/group/optmai/kademertins/melanoma/venv/bin/activate

DATA=/scratch/group/optmai/kademertins/melanoma
SEED=${SEED:-0}

case $SLURM_ARRAY_TASK_ID in
  0) NAME=bce;         ARGS="--loss bce  --sampler random" ;;
  1) NAME=bce_sampler; ARGS="--loss bce  --sampler dual" ;;
  2) NAME=aucm;        ARGS="--loss aucm --sampler dual" ;;
esac

python train.py $ARGS --seed $SEED --iters 4000 \
    --init $DATA/runs/ce_pretrain/best.pt \
    --split_csv $DATA/split.csv --img_dir $DATA/jpeg_256/train \
    --out_dir $DATA/runs/${NAME}_seed${SEED}
