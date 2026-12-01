#!/bin/bash
#SBATCH --job-name=tune
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --array=0-8
#SBATCH --output=tune_%A_%a.out

# Tuning round: 4 tries per condition (1 already done = runs/<cond>_seed0,
# i.e. 4000 iters, default lr, r=0.5). These are the other 3 per condition.
# All start from the CE checkpoint. Pick each condition's best on val AUROC.
#
#   BCE:           iters {1000,4000} x lr {1e-4, 3e-5}
#   BCE + sampler: iters {1000,4000} x r  {0.5, 0.2}
#   AUCM:          iters {1000,4000} x r  {0.5, 0.2}
#
# 1000-iteration runs check validation every 100 iters (10 checks);
# 4000-iteration runs every 200 (20 checks).

module load GCCcore/12.3.0 Python/3.11.3
source /scratch/group/optmai/kademertins/melanoma/venv/bin/activate

DATA=/scratch/group/optmai/kademertins/melanoma

case $SLURM_ARRAY_TASK_ID in
  # BCE (random batches): vary iterations and learning rate
  0) NAME=bce_it1000_lr1e-4;      ARGS="--loss bce  --sampler random --iters 1000 --eval_every 100 --lr 1e-4" ;;
  1) NAME=bce_it1000_lr3e-5;      ARGS="--loss bce  --sampler random --iters 1000 --eval_every 100 --lr 3e-5" ;;
  2) NAME=bce_it4000_lr3e-5;      ARGS="--loss bce  --sampler random --iters 4000 --eval_every 200 --lr 3e-5" ;;
  # BCE + sampler: vary iterations and r
  3) NAME=bce_sampler_it1000_r0.5; ARGS="--loss bce  --sampler dual --iters 1000 --eval_every 100 --r 0.5" ;;
  4) NAME=bce_sampler_it1000_r0.2; ARGS="--loss bce  --sampler dual --iters 1000 --eval_every 100 --r 0.2" ;;
  5) NAME=bce_sampler_it4000_r0.2; ARGS="--loss bce  --sampler dual --iters 4000 --eval_every 200 --r 0.2" ;;
  # AUCM: vary iterations and r
  6) NAME=aucm_it1000_r0.5;        ARGS="--loss aucm --sampler dual --iters 1000 --eval_every 100 --r 0.5" ;;
  7) NAME=aucm_it1000_r0.2;        ARGS="--loss aucm --sampler dual --iters 1000 --eval_every 100 --r 0.2" ;;
  8) NAME=aucm_it4000_r0.2;        ARGS="--loss aucm --sampler dual --iters 4000 --eval_every 200 --r 0.2" ;;
esac

python train.py $ARGS --seed 0 \
    --init $DATA/runs/ce_pretrain/best.pt \
    --split_csv $DATA/split.csv --img_dir $DATA/jpeg_256/train \
    --out_dir $DATA/runs/tune/${NAME}_seed0
