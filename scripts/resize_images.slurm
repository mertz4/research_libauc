#!/bin/bash
#SBATCH --job-name=resize256
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=32G
#SBATCH --output=resize256_%j.out

# CPU-only job: no GPU needed for resizing.
# Load the same Python you used for the download, e.g.:

module load GCCcore/12.3.0 Python/3.11.3
source /scratch/group/optmai/kademertins/melanoma/venv/bin/activate

DATA=/scratch/group/optmai/kademertins/melanoma

python resize_images.py \
    --src "$DATA/jpeg/train" \
    --dst "$DATA/jpeg_256/train" \
    --size 256 \
    --workers "$SLURM_CPUS_PER_TASK"
