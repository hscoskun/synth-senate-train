"""`senate-train check`: is this machine ready? Each check says ok / warn / FAIL and how to fix."""

from __future__ import annotations

import importlib.metadata as md
import os
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

from senate_train import REPO_ROOT
from senate_train.profile import Profile

LOCKED = ("torch", "transformers", "peft", "accelerate", "huggingface-hub")


@dataclass
class Check:
    level: str  # ok | warn | fail
    name: str
    message: str
    fix: str = ""

    def line(self) -> str:
        tag = {"ok": "[ok]  ", "warn": "[warn]", "fail": "[FAIL]"}[self.level]
        return f"{tag} {self.name}: {self.message}" + (f"\n         fix: {self.fix}" if self.fix
                                                        else "")


def _locked_versions() -> dict[str, str]:
    try:
        lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    return {p["name"]: p.get("version", "") for p in lock.get("package", [])}


def _on_home_or_cfs(path: Path) -> bool:
    p = str(Path(path).resolve())
    home = str(Path.home().resolve())
    return p.startswith(home) or p.startswith("/global/homes") or p.startswith("/global/cfs") \
        or p.startswith("/global/u1") or p.startswith("/global/u2")


def check_paths(profile: Profile) -> list[Check]:
    out = []
    for name, path in (("workdir", profile.workdir), ("hf_home", profile.hf_home)):
        if path is None:
            continue
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / ".write-test"
            probe.write_text("ok")
            probe.unlink()
            free = shutil.disk_usage(path).free / 1e9
            level = "ok" if free >= 50 else "warn"
            out.append(Check(level, name, f"{path} (writable, {free:.0f} GB free)",
                             "" if level == "ok" else "the 8B model needs ~16 GB; runs need a "
                             "few GB each"))
        except OSError as e:
            out.append(Check("fail", name, f"{path}: {e}", f"fix `{name}` in {profile.path}"))
    if profile.machine == "perlmutter":
        for name, path in (("workdir", profile.workdir), ("hf_home", profile.hf_home),
                           ("venv", Path(sys.prefix))):
            if path and _on_home_or_cfs(path):
                out.append(Check("warn", f"{name} location",
                                 f"{path} is on $HOME/CFS, where compute nodes have no file "
                                 "locks or mmap", "move it under $SCRATCH (README: Perlmutter)"))
    return out


def check_python(profile: Profile) -> list[Check]:
    out = [Check("ok", "python", f"{sys.version.split()[0]} at {sys.prefix}")]
    if not sys.platform.startswith("linux"):
        out.append(Check("ok", "training stack", "not installed on this OS (laptop mode: "
                         "pull, datasets, status work)"))
        return out
    locked, problems = _locked_versions(), []
    for pkg in LOCKED:
        try:
            have = md.version(pkg)
        except md.PackageNotFoundError:
            problems.append(f"{pkg} missing")
            continue
        if locked.get(pkg) and locked[pkg] != have:
            problems.append(f"{pkg} {have} (lock: {locked[pkg]})")
    if problems:
        out.append(Check("fail", "packages", ", ".join(problems), "run `uv sync` in the repo"))
    else:
        out.append(Check("ok", "packages", "torch/transformers/peft match uv.lock"))
    return out


def check_hf(profile: Profile, model: str) -> list[Check]:
    from senate_train import hub

    out = []
    token = profile.hf_token_path
    if token and not Path(token).exists():
        out.append(Check("fail", "hf token", f"no token at {token}",
                         "run `uv run hf auth login` (or fix hf_token_path in profile.yaml)"))
        return out
    try:
        me = hub.whoami()
        orgs = [o.get("name") for o in me.get("orgs", [])]
        if "synth-senate" in orgs:
            out.append(Check("ok", "hf login", f"{me.get('name')} (member of synth-senate)"))
        else:
            out.append(Check("fail", "hf login", f"{me.get('name')} is not in the synth-senate "
                             "org", "ask Nikolai for an invite"))
    except Exception as e:
        out.append(Check("fail", "hf login", f"{type(e).__name__}: {e}",
                         "run `uv run hf auth login`"))
        return out
    for repo, rtype, label in ((profile.data_repo, "dataset", "data repo"),
                               (profile.results_repo, "dataset", "results repo"),
                               (model, "model", "model")):
        problem = hub.access_problem(repo, rtype)
        out.append(Check("fail" if problem else "ok", label, problem or f"{repo} readable",
                         "request access on the model page" if problem and rtype == "model"
                         else ""))
    return out


def check_slurm(profile: Profile) -> list[Check]:
    from senate_train import slurm

    if profile.launcher != "slurm":
        return []
    if not slurm.available():
        return [Check("fail", "slurm", "sbatch not found", "run this on the cluster's login node")]
    out = [Check("ok", "slurm", "sbatch available")]
    account = str(profile.sbatch.get("account", ""))
    assocs = slurm.associations()
    if assocs and account:
        mine = [a for a in assocs if a["Account"].lower() == account.lower()]
        if not mine:
            out.append(Check("fail", "slurm account", f"{account!r} is not one of your accounts "
                             f"{sorted({a['Account'] for a in assocs})}", "fix sbatch.account"))
        else:
            a = mine[0]
            limits = ", ".join(f"{k}={a[k]}" for k in ("MaxJobs", "MaxSubmit", "MaxWall") if a[k])
            out.append(Check("ok", "slurm account", f"{account}" + (f" ({limits})" if limits
                                                                   else "")))
            if a.get("MaxSubmit") == "1":
                out.append(Check("warn", "slurm limits", "MaxSubmit=1: a job cannot queue its own "
                                 "next part", "after a time limit, run `senate-train resume RUN`"))
    env_account = os.environ.get("SBATCH_ACCOUNT")
    if env_account and account and env_account != account:
        out.append(Check("warn", "SBATCH_ACCOUNT", f"your shell sets {env_account}, profile says "
                         f"{account}; the shell value wins for sbatch", "make them match"))
    return out


def check_gpu() -> list[Check]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                              "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=30).stdout.strip().splitlines()
    except (OSError, subprocess.TimeoutExpired):
        return []
    checks = []
    for line in out[:1]:
        name, driver, mem = [x.strip() for x in line.split(",")]
        major = int(driver.split(".")[0]) if driver.split(".")[0].isdigit() else 0
        checks.append(Check("ok" if major >= 580 else "fail", "gpu",
                            f"{name}, driver {driver}, {mem}",
                            "" if major >= 580 else "torch 2.13 (CUDA 13) needs driver >= 580"))
    try:
        import torch

        if torch.cuda.is_available():
            x = torch.ones(256, 256, device="cuda", dtype=torch.bfloat16)
            float((x @ x).sum())
            checks.append(Check("ok", "torch cuda", f"torch {torch.__version__} sees the GPU"))
        else:
            checks.append(Check("fail", "torch cuda", "torch cannot use the GPU",
                                "check the driver and `uv sync`"))
    except ImportError:
        pass
    return checks


def run_all(profile: Profile, model: str) -> list[Check]:
    checks = [Check("ok", "profile", f"{profile.path} ({profile.machine}, {profile.launcher})")]
    for fn in (lambda: check_paths(profile), lambda: check_python(profile),
               lambda: check_hf(profile, model), lambda: check_slurm(profile), check_gpu):
        try:
            checks += fn()
        except Exception as e:  # a check must never crash `check`
            checks.append(Check("warn", "check error", f"{type(e).__name__}: {e}"))
    return checks
