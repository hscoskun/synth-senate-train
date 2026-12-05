#!/bin/bash
#SBATCH --job-name=senate-gen-eval
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# vLLM evaluation (logprob / direct / cot). Install vllm once on a login node first:
#   uv sync --extra vllm
# Usage:  sbatch slurm/gen_eval.sbatch <data> <out_dir> --mode {logprob,direct,cot} [extra args]
set -eo pipefail
source slurm/env.sh
# Great Lakes GPU nodes have no CUDA toolkit (nvcc) by default, so FlashInfer cannot JIT-compile
# its sampling kernels. Use vLLM's PyTorch sampler instead (attention already uses FlashAttention).
export VLLM_USE_FLASHINFER_SAMPLER=0
if [ $# -lt 2 ]; then echo "usage: sbatch $0 <data> <out_dir> --mode MODE [extra args]"; exit 1; fi
DATA=$1; OUT=$2; shift 2
uv run --extra vllm python scripts/generate_eval.py --data "$DATA" --out "$OUT" --chat-template "$@"
