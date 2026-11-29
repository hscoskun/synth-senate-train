#!/bin/bash
#SBATCH --job-name=senate-sft
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# Usage:  sbatch slurm/train.sbatch <data> <out_dir> [extra run_sft.py args]
#   e.g.  sbatch slurm/train.sbatch hf:processed/datasets/S1-K000383 results/S1-K000383 --max-train 200
set -eo pipefail
source slurm/env.sh
if [ $# -lt 2 ]; then echo "usage: sbatch $0 <data> <out_dir> [extra args]"; exit 1; fi
DATA=$1; OUT=$2; shift 2
uv run python scripts/run_sft.py --data "$DATA" --out "$OUT" --lora --chat-template "$@"
