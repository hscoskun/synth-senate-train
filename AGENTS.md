# Notes for contributors (people and coding agents)

- Package manager: uv. Add packages with `uv add <pkg>`; commit `uv.lock`.
- Data comes only from `make-dataset` output on HF (`synth-senate/data`). Do not build prompts here.
- Never commit model weights, results, logs, or tokens (see `.gitignore`).
- Keep `data.py` free of torch so its tests run anywhere.
- Name result folders by experiment ID from `docs/experiments.md` in synth-senate, e.g.
  `results/S1-<bioguide>`.
- Run `uv run pytest` and `uvx ruff check .` before opening a PR.
