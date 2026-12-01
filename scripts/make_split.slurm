#!/bin/bash
#SBATCH --job-name=make_split
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=make_split_%j.out

# Short CPU-only job: creates split.csv (patient-grouped, stratified 70/15/15).
# Requires pandas + scikit-learn in the venv. Install them once from the login
# terminal (compute nodes may not have internet):
#   source /scratch/group/optmai/kademertins/melanoma/venv/bin/activate
#   pip install pandas scikit-learn

module load GCCcore/12.3.0 Python/3.11.3
source /scratch/group/optmai/kademertins/melanoma/venv/bin/activate

DATA=/scratch/group/optmai/kademertins/melanoma

python make_split.py \
    --csv "$DATA/train.csv" \
    --out "$DATA/split.csv" \
    --seed 42
