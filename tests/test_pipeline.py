"""Stage orchestration with the torch engine replaced by fakes (runs on any OS)."""

import sys
import types

import pandas as pd
import pytest

from senate_train import hub, pipeline, recipes
from senate_train.files import read_json
from senate_train.rundir import Run


def make_run(tmp_path, toy_dir, recipe_name="lora", overrides=()):
    recipe = recipes.resolve(recipe_name, list(overrides))
    config = {"run_id": "toy__lora__s0", "config_hash": "x",
              "dataset": {"name": "toy", "ref": str(toy_dir), "local": True, "revision": "local"},
              "recipe_name": recipe_name, "recipe": recipe, "seed": 0,
              "model": {"name": str(tmp_path), "revision": "local"},
              "upload_path": "runs/toy__lora__s0",
              "created_by": {"user": "tester", "machine": "laptop"}}
    return Run.create(tmp_path / "runs" / "toy__lora__s0", config)


@pytest.fixture
def fake_engine(monkeypatch):
    """Fake engine modules; `behaviour` controls what train/evaluate do."""
    behaviour = {"train": "done", "evaluate": "done", "train_calls": 0, "eval_calls": 0}

    def train(run, *, train_examples, val_examples, **kw):
        behaviour["train_calls"] += 1
        if behaviour["train"] == "interrupted":
            run.set_stage("train", global_step=3, total_steps=10)
            return types.SimpleNamespace(status="interrupted", reason="deadline", best=None)
        if behaviour["train"] == "stuck":  # no progress in this segment
            return types.SimpleNamespace(status="interrupted", reason="deadline", best=None)
        if behaviour["train"] == "crash":
            raise RuntimeError("CUDA out of memory")
        run.adapter_dir.mkdir(parents=True, exist_ok=True)
        (run.adapter_dir / "adapter_config.json").write_text("{}")
        return types.SimpleNamespace(status="done", reason=None, best={"step": 2, "nll": 0.3})

    def evaluate(run, *, splits, **kw):
        behaviour["eval_calls"] += 1
        rows = [{"id": e.id, "split": s, "gold": e.label, "pred": "Yea",
                 "p_yea": 0.7, "correct": e.label == "Yea", "answer_mass": 0.9,
                 "bioguide_id": e.senator, "caucus_majority": e.meta.get("caucus_majority")}
                for s, exs in splits.items() for e in exs]
        pd.DataFrame(rows).to_parquet(run.path("predictions.parquet"))
        return behaviour["evaluate"]

    model = types.ModuleType("senate_train.engine.model")
    model.load_tokenizer = lambda d: object()
    model.env_info = lambda: {"gpu": "fake"}
    tr = types.ModuleType("senate_train.engine.train")
    tr.train = train
    ev = types.ModuleType("senate_train.engine.evaluate")
    ev.evaluate = evaluate
    for name, mod in (("senate_train.engine.model", model), ("senate_train.engine.train", tr),
                      ("senate_train.engine.evaluate", ev)):
        monkeypatch.setitem(sys.modules, name, mod)
    uploads = []
    monkeypatch.setattr(hub, "upload_run", lambda d, **kw: uploads.append(kw) or "url")
    behaviour["uploads"] = uploads
    return behaviour


def test_full_run(tmp_path, toy_dir, local_profile, fake_engine):
    run = make_run(tmp_path, toy_dir)
    assert pipeline.run_job(run.dir, local_profile) == 0
    run = Run.load(run.dir)
    assert run.state["status"] == "done"
    assert all(run.done(s) for s in ("train", "evaluate", "upload"))
    m = read_json(run.path("metrics.json"))
    assert m["splits"]["test"]["n"] == 12 and m["splits"]["val"]["n"] == 12
    assert [u["message"].endswith("(adapter)") for u in fake_engine["uploads"]] == [True, False]
    # running again does nothing new
    assert pipeline.run_job(run.dir, local_profile) == 0
    assert fake_engine["train_calls"] == 1 and fake_engine["eval_calls"] == 1


def test_deadline_in_slurm_writes_continue_marker(tmp_path, toy_dir, local_profile,
                                                  fake_engine, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    fake_engine["train"] = "interrupted"
    run = make_run(tmp_path, toy_dir)
    assert pipeline.run_job(run.dir, local_profile) == 3
    run = Run.load(run.dir)
    assert run.state["status"] == "interrupted" and run.continue_marker.exists()
    # the next segment removes the marker; with no progress it does not ask for another job
    fake_engine["train"] = "stuck"
    assert pipeline.run_job(run.dir, local_profile) == 3
    assert not run.continue_marker.exists()
    # then finishes
    fake_engine["train"] = "done"
    assert pipeline.run_job(run.dir, local_profile) == 0
    assert Run.load(run.dir).state["segments"] == 3


def test_upload_failure_is_not_fatal(tmp_path, toy_dir, local_profile, fake_engine,
                                     monkeypatch):
    def boom(d, **kw):
        raise ConnectionError("no internet on compute nodes")

    monkeypatch.setattr(hub, "upload_run", boom)
    run = make_run(tmp_path, toy_dir)
    assert pipeline.run_job(run.dir, local_profile) == 0
    run = Run.load(run.dir)
    assert run.state["status"] == "done" and run.stage("upload")["status"] == "failed"
    assert "no internet" in run.stage("upload")["error"]


def test_crash_marks_failed(tmp_path, toy_dir, local_profile, fake_engine):
    fake_engine["train"] = "crash"
    run = make_run(tmp_path, toy_dir)
    assert pipeline.run_job(run.dir, local_profile) == 1
    run = Run.load(run.dir)
    assert run.state["status"] == "failed" and "out of memory" in run.state["error"]
    assert "FAILED" in (run.logs_dir / "job.log").read_text()


def test_zeroshot_skips_training(tmp_path, toy_dir, local_profile, fake_engine):
    run = make_run(tmp_path, toy_dir, "zeroshot")
    assert run.stage("train")["status"] == "skipped"
    assert pipeline.run_job(run.dir, local_profile) == 0
    assert fake_engine["train_calls"] == 0 and fake_engine["eval_calls"] == 1


def test_logger_survives_unencodable_text(tmp_path, monkeypatch):
    import io

    strict = io.TextIOWrapper(io.BytesIO(), encoding="cp1251", errors="strict")
    monkeypatch.setattr(sys, "stdout", strict)
    log = pipeline.Logger(tmp_path / "job.log")
    log("choices: Yea -> ['ĠY', 'ea'] → ok")  # 'Ġ' and '→' are not in cp1251
    assert "ĠY" in (tmp_path / "job.log").read_text(encoding="utf-8")


def test_select_examples_respects_recipe(toy_dir):
    r = recipes.resolve("g1", ["eval.senators=T000001", "train.max_val_examples=5"])
    chosen = pipeline.select_examples(r, toy_dir, seed=0)
    assert len(chosen["train"]) == 40 and len(chosen["val"]) == 5
    assert {e.senator for e in chosen["eval"]["test"]} == {"T000001"}
