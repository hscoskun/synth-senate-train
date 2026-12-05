"""End to end on CPU: `run` with a local profile, a tiny model and toy data (upload faked)."""

import argparse

import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from torch_fixtures import build_tiny_model, tiny_overrides  # noqa: E402

from senate_train import commands, hub, recipes  # noqa: E402
from senate_train.cli import main  # noqa: E402
from senate_train.files import read_json  # noqa: E402
from senate_train.metrics import compute_metrics  # noqa: E402
from senate_train.rundir import STAGES, Run  # noqa: E402
from senate_train.sizing import load_speeds  # noqa: E402

pytestmark = pytest.mark.torch


@pytest.fixture
def tiny(tmp_path):
    return build_tiny_model(tmp_path / "m")


@pytest.fixture
def uploads(monkeypatch):
    sent = []
    monkeypatch.setattr(hub, "upload_run", lambda d, **kw: sent.append(kw) or "url")
    return sent


def test_run_end_to_end(local_profile, toy_dir, tiny, uploads, capsys):
    recipe = recipes.resolve("lora", tiny_overrides(tiny))
    run, lengths = commands.prepare_run(local_profile, str(toy_dir), "lora", recipe, 0, "e2e")
    assert lengths and max(lengths["train"]) < 1024 and len(lengths["eval"]) == 24
    assert commands.launch(local_profile, run, lengths) == 0
    run = Run.load(run.dir)
    assert run.state["status"] == "done" and all(run.done(s) for s in STAGES)
    pred = pd.read_parquet(run.path("predictions.parquet"))
    metrics = read_json(run.path("metrics.json"))
    assert metrics["splits"] == compute_metrics(pred)["splits"]  # recomputable on a laptop
    assert metrics["splits"]["test"]["baselines"]["always_yea"] is not None
    assert read_json(run.path("best.json"))["evals"]
    assert (run.adapter_dir / "adapter_model.safetensors").exists()
    assert not run.checkpoints_dir.exists()  # removed once training was recorded as done
    assert [u["path_in_repo"] for u in uploads] == ["runs/toy_easy__lora__s0__e2e"] * 2

    # the commands people use afterwards
    assert main(["status"]) == 0 and main(["status", run.id]) == 0
    out = capsys.readouterr().out
    assert "toy_easy__lora__s0__e2e" in out and "best val step" in out and "test     accuracy" in out
    assert main(["resume", run.id]) == 0 and "already done" in capsys.readouterr().out
    assert main(["upload", run.id]) == 0 and len(uploads) == 3

    # zero-shot on the same data (experiment P2 style): no training stage
    zs = recipes.resolve("zeroshot", [f"model={tiny}", "max_prompt_tokens=1024"])
    zrun, zl = commands.prepare_run(local_profile, str(toy_dir), "zeroshot", zs, None, None)
    assert zrun.id == "toy_easy__zeroshot"
    assert commands.launch(local_profile, zrun, zl) == 0
    assert Run.load(zrun.dir).stage("train")["status"] == "skipped"


def test_fetch_and_estimate_on_cpu(local_profile, toy_dir, tiny, tmp_path, capsys):
    recipe_file = tmp_path / "tiny.yaml"
    recipe_file.write_text("extends: lora\n" + "".join(
        f"{k.split('.', 1)[0]}: {v}\n" for k, v in (o.split("=", 1) for o in tiny_overrides(tiny))
        if "." not in k))
    assert main(["fetch", str(toy_dir), "--recipe", str(recipe_file)]) == 0
    assert "checks passed" in capsys.readouterr().out
    args = argparse.Namespace(profile=None, recipe="lora", set=tiny_overrides(tiny),
                              datasets=[str(toy_dir)], allow_cpu=True)
    assert commands.cmd_estimate(args) == 0
    out = capsys.readouterr().out
    assert "train_h" in out and "time_limit" in out and "senate-train run" in out
    speeds = load_speeds(local_profile.workdir / "throughput.json")
    assert len(speeds) == 1 and next(iter(speeds.values())).forward.total([100]) > 0
