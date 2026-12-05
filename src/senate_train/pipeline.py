"""`senate-train _job <run_dir>`: one segment of a run (inside a Slurm job or a terminal).

Stages: train -> evaluate -> upload. Each is skipped when state.json says it is done, so the
same command continues a run after a time limit, preemption, crash or Ctrl-C. When a segment
stops at the deadline having made progress, it leaves a `.continue` marker and job.sh queues
the next segment.
"""

from __future__ import annotations

import os
import shutil
import socket
import sys
import traceback
from pathlib import Path

from senate_train import hub
from senate_train.control import Deadline, StopFlag
from senate_train.data import available_splits, load_split
from senate_train.files import now_iso, read_json, write_json
from senate_train.profile import Profile, load_profile
from senate_train.rundir import Run

MAX_SEGMENTS = 20
DEFAULT_VAL_SAMPLE = 1000


def utf8_output() -> None:
    """Never let a non-ASCII character in a log line crash a run (e.g. a cp1251 console)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


class Logger:
    """print + append to <run>/logs/job.log. Logging problems never stop a run."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path

    def __call__(self, msg: str) -> None:
        line = f"[{now_iso()}] {msg}"
        try:
            print(line, flush=True)
        except (UnicodeEncodeError, OSError):
            try:
                print(line.encode("ascii", "replace").decode("ascii"), flush=True)
            except OSError:
                pass
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass


def _progress(run: Run) -> tuple:
    s = run.state["stages"]
    return (s["train"].get("global_step", 0), s["evaluate"].get("chunks_done", 0),
            tuple(v["status"] for v in s.values()))


def select_examples(recipe: dict, folder: Path, seed: int, *, train: bool = True) -> dict:
    """The exact examples a run uses (the CLI's estimates and the job share this):
    train: training examples; val: the validation sample scored during training;
    eval: {split: examples} scored by the final evaluation (eval.senators etc. applied)."""
    splits = available_splits(folder)
    tr = recipe.get("train")
    out: dict = {"train": [], "val": [], "eval": {}}
    if tr is not None and train:
        out["train"] = load_split(folder, "train", max_examples=tr["max_train_examples"],
                                  seed=seed)
        if "val" in splits:
            out["val"] = load_split(folder, "val", max_examples=tr["max_val_examples"], seed=seed)
    limit = tr["max_val_examples"] if tr is not None else DEFAULT_VAL_SAMPLE
    ev = recipe["eval"]
    for split in ev["splits"]:
        if split in splits:
            out["eval"][split] = load_split(folder, split, senators=ev["senators"],
                                            max_per_senator=ev["max_examples_per_senator"],
                                            max_examples=limit if split == "val" else None,
                                            seed=seed)
    return out


def upload(run: Run, profile: Profile, final: bool, log=print) -> bool:
    """Upload the run folder (never checkpoints/ or evals/). Failure is reported, not fatal."""
    path = run.config.get("upload_path") or f"runs/{run.id}"
    what = "results" if final else "adapter"
    try:
        url = hub.upload_run(run.dir, results_repo=profile.results_repo, path_in_repo=path,
                             message=f"{run.config['created_by']['user']}: {run.id} ({what})")
    except Exception as e:
        log(f"upload failed ({type(e).__name__}: {e}); retry with: senate-train upload {run.id}")
        if final:
            run.set_stage("upload", status="failed", error=f"{type(e).__name__}: {e}")
        return False
    log(f"uploaded {what} to {profile.results_repo}/{path}")
    if final:
        run.set_stage("upload", status="done", url=url, uploaded_at=now_iso(), error=None)
    return True


def write_metrics(run: Run) -> dict:
    import pandas as pd

    from senate_train.metrics import compute_metrics

    pred = pd.read_parquet(run.path("predictions.parquet"))
    metrics = {"run_id": run.id, "dataset": run.config["dataset"]["name"],
               "recipe": run.config["recipe_name"], "seed": run.config.get("seed"),
               "model": run.config["model"]["name"], **compute_metrics(pred)}
    best = run.path("best.json")
    if best.exists():
        metrics["selected_adapter"] = read_json(best).get("best")
    write_json(run.path("metrics.json"), metrics)
    return metrics


def _record_env(run: Run) -> None:
    from senate_train.engine.model import env_info

    path = run.path("env.json")
    segments = read_json(path) if path.exists() else []
    segments.append({"segment": run.state["segments"], "at": now_iso(), **env_info()})
    write_json(path, segments)


def run_job(run_dir: Path, profile: Profile | None = None) -> int:
    """0 = finished (or nothing left), 3 = interrupted (resume later), 1 = failed."""
    utf8_output()
    run = Run.load(run_dir)
    profile = profile or load_profile()
    profile.apply_env()
    log = Logger(run.logs_dir / "job.log")
    run.continue_marker.unlink(missing_ok=True)
    deadline, stop = Deadline.from_env(), StopFlag().install()
    before = _progress(run)
    run.state["segments"] += 1
    run.state["status"] = "running"
    run.state["error"] = None
    if os.environ.get("SLURM_JOB_ID"):
        run.state["current_job"] = os.environ["SLURM_JOB_ID"]
    run.save()
    log(f"=== {run.id}: segment {run.state['segments']} on {socket.gethostname()}"
        + (f", {deadline.remaining() / 3600:.2f} h until the time limit" if deadline.end else ""))
    try:
        _record_env(run)
        model_dir, _ = hub.model_snapshot(run.config["model"]["name"],
                                          revision=run.config["model"]["revision"],
                                          local_only=True)
        ds = run.config["dataset"]
        folder, _ = hub.dataset_snapshot(ds["ref"], data_repo=profile.data_repo,
                                         revision=None if ds["local"] else ds["revision"],
                                         local_only=True)
        from senate_train.engine.model import load_tokenizer

        tokenizer = load_tokenizer(model_dir)

        need_train = run.training and not run.done("train")
        chosen = select_examples(run.recipe, folder, run.seed, train=need_train)
        if need_train:
            from senate_train.engine.train import train

            run.set_stage("train", status="running")
            res = train(run, model_dir=model_dir, tokenizer=tokenizer,
                        train_examples=chosen["train"], val_examples=chosen["val"],
                        deadline=deadline, stop=stop, log=log)
            if res.status != "done":
                return _interrupted(run, res.reason or "stopped", before, log)
            run.set_stage("train", status="done", best=res.best, finished_at=now_iso())
            shutil.rmtree(run.checkpoints_dir, ignore_errors=True)
            upload(run, profile, final=False, log=log)

        if not run.done("evaluate"):
            from senate_train.engine.evaluate import evaluate

            run.set_stage("evaluate", status="running")
            status = evaluate(run, model_dir=model_dir, tokenizer=tokenizer,
                              splits=chosen["eval"], deadline=deadline, stop=stop, log=log)
            if status != "done":
                return _interrupted(run, stop.reason or "deadline", before, log)
            metrics = write_metrics(run)
            run.set_stage("evaluate", status="done", finished_at=now_iso())
            test = metrics["splits"].get("test") or {}
            if test:
                log(f"test: accuracy {test.get('accuracy')}, balanced "
                    f"{test.get('balanced_accuracy')}, baselines {test.get('baselines')}")

        run.state["status"] = "done"
        run.save()
        if not run.done("upload"):
            upload(run, profile, final=True, log=log)
        log(f"=== {run.id}: done")
        return 0
    except KeyboardInterrupt:
        return _interrupted(run, "SIGINT", before, log)
    except Exception as e:
        run.state["status"] = "failed"
        run.state["error"] = f"{type(e).__name__}: {e}"
        run.save()
        log(f"FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        return 1


def _interrupted(run: Run, reason: str, before: tuple, log) -> int:
    run.state["status"] = "interrupted"
    run.state["interrupted_reason"] = reason
    run.save()
    progressed = _progress(run) != before
    in_slurm = bool(os.environ.get("SLURM_JOB_ID"))
    if in_slurm and reason == "deadline" and progressed and run.state["segments"] < MAX_SEGMENTS:
        run.continue_marker.write_text(reason, encoding="utf-8")
        log(f"stopped at the time limit ({reason}); the job queues the next part")
    else:
        why = "" if progressed else " (no progress in this part, so not continuing automatically)"
        log(f"stopped ({reason}){why}; continue with: senate-train resume {run.id}")
    return 3


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: senate-train _job <run_dir>", file=sys.stderr)
        return 2
    return run_job(Path(argv[0]))
