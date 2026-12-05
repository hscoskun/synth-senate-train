# Notes for contributors (people and coding agents)

- Package manager: uv. Add packages with `uv add <pkg>` (GPU-only packages: `uv add --group train
  "<pkg>; sys_platform == 'linux'"`); commit `uv.lock`. `uv sync` must keep working on Windows/Mac
  laptops (no torch there).
- Data comes only from `make-dataset` output on HF (`synth-senate/data`, `datasets/<name>/`). Do not
  build or edit prompts here; `data.py` only renders the dataset's messages (plain text or a chat
  template).
- Keep torch out of everything except `src/senate_train/engine/`, and import the engine lazily, so
  laptop commands (`pull`, `datasets`, `status`) and `data.py`/`metrics.py` tests run anywhere.
- `huggingface_hub` is imported inside functions: the CLI sets `HF_HOME`/`HF_TOKEN_PATH` from the
  profile first.
- Never commit model weights, results, logs, tokens or `profile.yaml` (see `.gitignore`).
- Run IDs start with the dataset name, which starts with the experiment ID from synth-senate
  `docs/experiments.md` (e.g. `S1-118-nikolai-C001035__lora__s0`).
- Test results must never drive a setting; choose settings on validation (`docs/decisions.md` T5).
- Every new behaviour gets a test. Before a PR: `uv run pytest`, the torch tests on CPU
  (`uv run --with torch==2.13.0 --with transformers==5.17.0 --with peft==0.22.0
  --with accelerate==1.15.0 pytest -m torch`), and `uvx ruff check .`.
- Design records: `docs/decisions.md`; output format: `docs/results.md`.
