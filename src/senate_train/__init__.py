"""senate-train: train, validate, test and publish LLM senator-vote models (synth-senate)."""

from pathlib import Path

__version__ = "0.2.0"

# The repo checkout (src/senate_train/__init__.py -> repo root). uv installs the project in
# editable mode, so recipes (configs/recipes/) and profile templates (profiles/) are found here.
REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_REPO = "synth-senate/data"
RESULTS_REPO = "synth-senate/results"
