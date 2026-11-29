# Sourced by every job script (run sbatch from the top of the repo). Based on HW3 slurm/env.sh.
export PATH="${HOME}/.local/bin:${PATH}"            # where uv is installed
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"   # model downloads (8B model is ~16 GB)
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # avoids GPU memory fragmentation
mkdir -p "${HF_HOME}" logs
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
