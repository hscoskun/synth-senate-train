"""A run folder: run.yaml (what to run; fixed at creation) and state.json (progress).

<workdir>/runs/<run_id>/
  run.yaml  state.json  job.sh  env.json  train_log.jsonl  logs/
  checkpoints/  evals/        (local only: resume state, one adapter per validation)
  adapter/ best.json          (the selected adapter)
  predictions/ (chunks) -> predictions.parquet   metrics.json
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from senate_train.files import now_iso, read_json, read_yaml, write_json, write_yaml

STAGES = ("train", "evaluate", "upload")


@dataclass
class Run:
    dir: Path
    config: dict
    state: dict

    # --- identity / settings
    @property
    def id(self) -> str:
        return self.config["run_id"]

    @property
    def recipe(self) -> dict:
        return self.config["recipe"]

    @property
    def training(self) -> bool:
        return self.recipe.get("train") is not None

    @property
    def seed(self) -> int:
        return int(self.config.get("seed") or 0)

    # --- paths
    def path(self, *parts: str) -> Path:
        return self.dir.joinpath(*parts)

    @property
    def logs_dir(self) -> Path:
        return self.path("logs")

    @property
    def checkpoints_dir(self) -> Path:
        return self.path("checkpoints")

    @property
    def evals_dir(self) -> Path:
        return self.path("evals")

    @property
    def adapter_dir(self) -> Path:
        return self.path("adapter")

    @property
    def predictions_dir(self) -> Path:
        return self.path("predictions")

    @property
    def continue_marker(self) -> Path:
        return self.path(".continue")

    # --- load / save
    @classmethod
    def load(cls, run_dir: Path) -> "Run":
        run_dir = Path(run_dir)
        if not (run_dir / "run.yaml").exists():
            raise FileNotFoundError(f"not a run folder (no run.yaml): {run_dir}")
        state = read_json(run_dir / "state.json") if (run_dir / "state.json").exists() else {}
        run = cls(run_dir, read_yaml(run_dir / "run.yaml"), state)
        run._fill_state()
        return run

    @classmethod
    def create(cls, run_dir: Path, config: dict) -> "Run":
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        write_yaml(run_dir / "run.yaml", config)
        run = cls(run_dir, config, {})
        run._fill_state()
        run.save()
        return run

    def _fill_state(self) -> None:
        s = self.state
        s.setdefault("status", "created")
        s.setdefault("segments", 0)
        s.setdefault("jobs", [])
        s.setdefault("error", None)
        stages = s.setdefault("stages", {})
        for name in STAGES:
            stages.setdefault(name, {"status": "pending"})
        if not self.training and stages["train"]["status"] == "pending":
            stages["train"]["status"] = "skipped"

    def save(self) -> None:
        self.state["updated_at"] = now_iso()
        write_json(self.dir / "state.json", self.state)

    def stage(self, name: str) -> dict:
        return self.state["stages"][name]

    def set_stage(self, name: str, **fields) -> None:
        self.state["stages"][name].update(fields)
        self.save()

    def done(self, name: str) -> bool:
        return self.stage(name)["status"] in ("done", "skipped")

    @property
    def last_job(self) -> dict | None:
        return self.state["jobs"][-1] if self.state["jobs"] else None
