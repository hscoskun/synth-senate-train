#!/bin/bash
#SBATCH --job-name=senate-eval
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Usage:  sbatch slurm/eval.sbatch <data> <out_dir> [extra evaluate.py args, e.g. --adapter DIR]
set -eo pipefail
source slurm/env.sh
if [ $# -lt 2 ]; then echo "usage: sbatch $0 <data> <out_dir> [extra args]"; exit 1; fi
DATA=$1; OUT=$2; shift 2
uv run python scripts/evaluate.py --data "$DATA" --out "$OUT" --chat-template "$@"
