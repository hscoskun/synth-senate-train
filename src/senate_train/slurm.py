"""Slurm: render a run's job.sh from the profile and talk to sbatch/squeue/sacct/scancel."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from pathlib import Path

from senate_train.profile import Profile
from senate_train.sizing import format_time

ACTIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "REQUEUED", "REQUEUE_HOLD",
          "REQUEUE_FED", "RESIZING", "SUSPENDED", "STAGE_OUT", "SIGNALING"}


class SlurmError(Exception):
    pass


def available() -> bool:
    return shutil.which("sbatch") is not None


def sbatch_lines(options: dict) -> list[str]:
    lines = []
    for key, value in options.items():
        if value is None or value is False:
            continue
        lines.append(f"#SBATCH --{key}" if value is True else f"#SBATCH --{key}={value}")
    return lines


def render_job_script(*, run_id: str, run_dir: Path, profile: Profile, time_limit_s: int,
                      python: str, profile_path: Path) -> str:
    """One job = one segment of a run. If it stops before the time limit with work left, it
    queues the next segment itself: `scontrol requeue` (same job id; fine with one-job limits),
    else `sbatch --dependency`, else it prints the resume command."""
    q = shlex.quote
    rd = str(run_dir)
    head = ["#!/bin/bash",
            f"#SBATCH --job-name=st-{run_id[:40]}",
            f"#SBATCH --output={rd}/logs/slurm-%j.out",
            "#SBATCH --open-mode=append",
            "#SBATCH --requeue",
            f"#SBATCH --time={format_time(time_limit_s)}",
            *sbatch_lines(profile.sbatch),
            f"# Written by `senate-train run` for {run_id}.",
            f"# Continue it later with: senate-train resume {run_id}"]
    # no `set -u`: a sourced setup script (e.g. a cluster proxy script) may use unset variables
    env = [f"export SENATE_TRAIN_PROFILE={q(str(profile_path))}",
           "export SENATE_TRAIN_JOB_START=$(date +%s)",
           f"export SENATE_TRAIN_TIME_LIMIT={int(time_limit_s)}",
           "export TOKENIZERS_PARALLELISM=false",
           "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"]
    if profile.hf_home:
        env.append(f"export HF_HOME={q(str(profile.hf_home))}")
    if profile.hf_token_path:
        env.append(f"export HF_TOKEN_PATH={q(str(profile.hf_token_path))}")
    job_sh, marker = q(rd + "/job.sh"), q(rd + "/.continue")
    body = [f"{q(python)} -m senate_train _job {q(rd)}",
            "code=$?",
            f"if [ -f {marker} ]; then",
            '  echo "[senate-train] stopped before the time limit; queueing the next part"',
            '  if scontrol requeue "$SLURM_JOB_ID"; then exit 0; fi',
            f'  if sbatch --dependency=afterany:"$SLURM_JOB_ID" {job_sh}; then exit 0; fi',
            '  echo "[senate-train] could not queue the next part; run: senate-train resume '
            f'{run_id}"',
            "fi",
            "exit $code"]
    return "\n".join(head + list(profile.setup) + env + body) + "\n"


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except FileNotFoundError:
        raise SlurmError(f"{cmd[0]} not found: is this a Slurm login node?") from None
    except subprocess.TimeoutExpired:
        raise SlurmError(f"{' '.join(cmd)} timed out") from None
    if check and proc.returncode != 0:
        raise SlurmError(f"{' '.join(cmd)} failed: {proc.stderr.strip() or proc.stdout.strip()}")
    return proc


def submit(script: Path) -> str:
    out = _run(["sbatch", "--parsable", str(script)]).stdout.strip()
    job_id = out.split(";")[0].strip()
    if not job_id.split("_")[0].isdigit():
        raise SlurmError(f"unexpected sbatch output: {out!r}")
    return job_id


def job_state(job_id: str) -> str | None:
    """RUNNING / PENDING / COMPLETED / TIMEOUT / ... or None if Slurm doesn't know the job."""
    try:
        out = _run(["squeue", "-h", "-j", str(job_id), "-o", "%T"], check=False).stdout.strip()
        if out:
            return out.splitlines()[0].strip()
        out = _run(["sacct", "-n", "-X", "-P", "-j", str(job_id), "-o", "State"],
                   check=False).stdout.strip()
    except SlurmError:
        return None
    return out.splitlines()[0].split()[0].strip() if out else None


def is_active(state: str | None) -> bool:
    return bool(state) and state.split()[0] in ACTIVE


def cancel(job_id: str) -> None:
    _run(["scancel", str(job_id)])


def associations(user: str | None = None) -> list[dict]:
    """The user's accounts and their limits (sacctmgr); [] when unavailable."""
    user = user or os.environ.get("USER", "")
    fields = ["Account", "Partition", "QOS", "MaxJobs", "MaxSubmit", "MaxWall"]
    try:
        out = _run(["sacctmgr", "-n", "-P", "show", "assoc", f"user={user}",
                    f"format={','.join(fields)}"], check=False).stdout
    except SlurmError:
        return []
    return [dict(zip(fields, line.split("|"))) for line in out.splitlines() if line.strip()]
