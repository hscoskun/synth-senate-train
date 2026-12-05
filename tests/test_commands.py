"""CLI-level behaviour that needs no GPU and no network."""

import argparse

import pytest

from senate_train import commands, recipes, slurm
from senate_train.cli import build_parser, main
from senate_train.rundir import Run
from senate_train.sizing import Fit, Speed, save_speed, speed_key


@pytest.fixture(autouse=True)
def no_tokenizer(monkeypatch):
    """These tests use an empty folder as the 'model'; skip tokenizer loading everywhere."""
    monkeypatch.setattr(commands, "try_tokenizer", lambda model_dir: None)


def test_parser_knows_every_command():
    p = build_parser()
    for argv in (["setup", "--template", "greatlakes", "--yes"], ["check"], ["smoke-test"],
                 ["datasets"], ["fetch", "D"], ["estimate", "D", "E"],
                 ["run", "D", "--seed", "0", "1", "--set", "train.epochs=1", "--tag", "t"],
                 ["status"], ["resume", "R"], ["cancel", "R"], ["upload", "--all"], ["pull"],
                 ["pull", "--smoke"], ["_job", "/tmp/run"]):
        args = p.parse_args(argv)
        assert args.command == argv[0]


def test_set_requires_tag(local_profile):
    args = argparse.Namespace(profile=None, recipe="lora", set=["train.epochs=1"], tag=None,
                              seed=None, datasets=["D"], dry_run=False, force=False, yes=False,
                              time=None)
    with pytest.raises(commands.UserError, match="--tag"):
        commands.cmd_run(args)


def test_prepare_run_creates_and_protects(local_profile, toy_dir, tmp_path):
    recipe = recipes.resolve("lora", [f"model={tmp_path}"])  # local "model": no network
    run, _ = commands.prepare_run(local_profile, str(toy_dir), "lora", recipe, 0, "t")
    assert run.id == "toy_easy__lora__s0__t" and run.config["dataset"]["local"]
    assert run.config["dataset"]["checks"]["splits"]["train"]["n"] == 40
    # same settings: continue the same run
    again, _ = commands.prepare_run(local_profile, str(toy_dir), "lora", recipe, 0, "t")
    assert again.dir == run.dir
    # different settings under the same name: refused
    other = recipes.resolve("lora", [f"model={tmp_path}", "train.lr=1e-3"])
    with pytest.raises(commands.UserError, match="different settings"):
        commands.prepare_run(local_profile, str(toy_dir), "lora", other, 0, "t")
    # finished runs are not redone without --force
    run.state["status"] = "done"
    run.save()
    with pytest.raises(commands.UserError, match="already done"):
        commands.prepare_run(local_profile, str(toy_dir), "lora", recipe, 0, "t")
    fresh, _ = commands.prepare_run(local_profile, str(toy_dir), "lora", recipe, 0, "t",
                                    force=True)
    assert Run.load(fresh.dir).state["status"] == "created"


def test_size_job_uses_measured_speed(local_profile):
    p = local_profile
    p.launcher, p.max_time, p.gpu_family = "slurm", "04:00:00", "A40"
    recipe = recipes.resolve("lora")
    lengths = {"train": [3000] * 3500, "val": [3000] * 170, "eval": [3000] * 1420}
    limit, jobs, note = commands.size_job(p, recipe, lengths)
    assert limit == 4 * 3600 and jobs == 0 and "estimate" in note  # nothing measured yet
    save_speed(p.workdir / "throughput.json",
               Speed(key=speed_key("A40", recipe["model"], 16, True), gpu="NVIDIA A40",
                     model=recipe["model"], train=Fit(0, 1e-3, 0), forward=Fit(0, 3e-4, 0),
                     load_seconds=120))
    limit, jobs, note = commands.size_job(p, recipe, lengths)
    # 2 epochs x 3500 x 3 s = 21000 s train -> longer than 4 h, so several jobs
    assert limit == 4 * 3600 and jobs >= 2 and "estimated" in note
    p.max_time = "48:00:00"
    limit, jobs, _ = commands.size_job(p, recipe, lengths)
    assert jobs == 1 and limit % 900 == 0 and limit < 48 * 3600


def test_slurm_launch_writes_job_and_blocks_duplicates(local_profile, toy_dir, tmp_path,
                                                       monkeypatch, capsys):
    p = local_profile
    p.launcher, p.max_time, p.gpu_family = "slurm", "04:00:00", "A40"
    p.sbatch = {"account": "acct", "partition": "spgpu", "gpus": 1}
    recipe = recipes.resolve("lora", [f"model={tmp_path}"])
    run, lengths = commands.prepare_run(p, str(toy_dir), "lora", recipe, 0, "s")
    monkeypatch.setattr(slurm, "submit", lambda script: "4242")
    monkeypatch.setattr(slurm, "job_state", lambda job: "PENDING")
    assert commands.launch(p, run, lengths) == 0
    run = Run.load(run.dir)
    assert run.state["status"] == "submitted" and run.last_job["id"] == "4242"
    script = run.path("job.sh").read_text()
    assert "#SBATCH --time=04:00:00" in script and "#SBATCH --account=acct" in script
    assert run.logs_dir.is_dir()  # Slurm needs the --output folder to exist before the job
    with pytest.raises(commands.UserError, match="already queued"):
        commands.prepare_run(p, str(toy_dir), "lora", recipe, 0, "s")
    monkeypatch.setattr(commands, "load", lambda args: p)
    assert main(["status"]) == 0
    assert "submitted (pending)" in capsys.readouterr().out


def test_status_with_no_runs(local_profile, capsys):
    assert main(["status"]) == 0
    assert "no runs yet" in capsys.readouterr().out


def test_errors_are_short(local_profile, capsys):
    assert main(["resume", "nope"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: no run matches") and "Traceback" not in err
