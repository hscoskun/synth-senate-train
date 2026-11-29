#!/bin/bash
# One-time setup, run on a LOGIN node:   bash slurm/setup_greatlakes.sh
set -eo pipefail
mkdir -p logs
if ! command -v uv >/dev/null && [ ! -x "${HOME}/.local/bin/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="${HOME}/.local/bin:${PATH}"
uv sync          # creates .venv with the exact versions in uv.lock (downloads Python 3.12 if needed)
uv run python -c "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"
echo "Next: log in to Hugging Face (needed for Llama and the team dataset):  uv run hf auth login"
