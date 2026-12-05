import os
import shutil
import subprocess
from pathlib import Path

import pytest

from senate_train.profile import Profile
from senate_train.slurm import is_active, render_job_script, sbatch_lines


def profile() -> Profile:
    return Profile(user="u", machine="greatlakes", launcher="slurm", workdir=Path("/w"),
                   hf_home=Path("/w/hf"), hf_token_path=Path("/home/u/.cache/huggingface/token"),
                   max_time="04:00:00",
                   sbatch={"account": "cse595f26_class", "partition": "spgpu", "gpus": 1,
                           "exclusive": False, "requeue-ok": True},
                   setup=["source /etc/profile.d/http_proxy.sh 2>/dev/null || true"])


def test_sbatch_lines():
    assert sbatch_lines({"a": 1, "b": True, "c": False, "d": None}) == ["#SBATCH --a=1",
                                                                         "#SBATCH --b"]


def test_job_script():
    s = render_job_script(run_id="S1-x__lora__s0", run_dir=Path("/w/runs/S1-x__lora__s0"),
                          profile=profile(), time_limit_s=5400, python="/venv/bin/python",
                          profile_path=Path("/repo/profile.yaml"))
    lines = s.splitlines()
    assert lines[0] == "#!/bin/bash"
    for expected in ("#SBATCH --time=01:30:00", "#SBATCH --requeue", "#SBATCH --open-mode=append",
                     "#SBATCH --account=cse595f26_class", "#SBATCH --partition=spgpu",
                     "#SBATCH --gpus=1", "#SBATCH --requeue-ok",
                     "source /etc/profile.d/http_proxy.sh 2>/dev/null || true",
                     "export SENATE_TRAIN_TIME_LIMIT=5400", "/venv/bin/python -m senate_train _job"):
        assert any(line.startswith(expected) for line in lines), expected
    assert not any("exclusive" in line for line in lines)
    assert "set -u" not in s  # sourced cluster scripts may use unset variables
    # the job queues its next part only when the run left a .continue marker
    assert 'scontrol requeue "$SLURM_JOB_ID"' in s and "--dependency=afterany" in s
    assert s.index(".continue") > s.index("_job")
    # all #SBATCH lines come before the first command
    first_cmd = next(i for i, x in enumerate(lines) if x and not x.startswith("#"))
    assert all(not x.startswith("#SBATCH") for x in lines[first_cmd:])


def _run_job_script(tmp_path, python_body: str, scontrol_exit: int):
    """Render job.sh, then run it with bash and fake python/scontrol/sbatch on PATH."""
    rd = tmp_path / "run"
    (rd / "logs").mkdir(parents=True)
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    calls = (rd / "calls").as_posix()
    fakes = {"fakepy": f'echo "python $*" >> "{calls}"\n{python_body}',
             "scontrol": f'echo "scontrol $*" >> "{calls}"\nexit {scontrol_exit}',
             "sbatch": f'echo "sbatch $*" >> "{calls}"\nexit 0'}
    for name, body in fakes.items():
        (bin_ / name).write_text(f"#!/bin/bash\n{body}\n", newline="\n")
        os.chmod(bin_ / name, 0o755)
    script = render_job_script(run_id="r", run_dir=rd, profile=profile(), time_limit_s=600,
                               python=str(bin_ / "fakepy"), profile_path=tmp_path / "p.yaml")
    if os.name == "nt":  # Git Bash wants forward slashes
        script = script.replace("\\", "/")
    (rd / "job.sh").write_text(script, newline="\n")
    env = {**os.environ, "PATH": f"{bin_.as_posix()}{os.pathsep}{os.environ['PATH']}",
           "SLURM_JOB_ID": "77"}
    proc = subprocess.run([BASH, (rd / "job.sh").as_posix()], env=env, capture_output=True,
                          text=True, timeout=60)
    return proc, (rd / "calls").read_text() if (rd / "calls").exists() else ""


# A real bash (Linux, or Git Bash on Windows; not the WSL launcher in System32, which cannot see
# Windows paths). The resolved path matters: Windows would pick System32\bash.exe for "bash".
BASH = shutil.which("bash")
bash_only = pytest.mark.skipif(BASH is None or "system32" in BASH.lower(), reason="needs bash")


@bash_only
def test_job_script_requeues_itself_when_asked(tmp_path):
    marker = (tmp_path / "run" / ".continue").as_posix()
    proc, calls = _run_job_script(tmp_path, f'touch "{marker}"\nexit 3', scontrol_exit=0)
    assert "python -m senate_train _job" in calls and "scontrol requeue 77" in calls
    assert "sbatch" not in calls and proc.returncode == 0


@bash_only
def test_job_script_falls_back_to_sbatch(tmp_path):
    marker = (tmp_path / "run" / ".continue").as_posix()
    proc, calls = _run_job_script(tmp_path, f'touch "{marker}"\nexit 3', scontrol_exit=1)
    assert "scontrol requeue 77" in calls and "sbatch --dependency=afterany:77" in calls


@bash_only
def test_job_script_stops_when_done(tmp_path):
    proc, calls = _run_job_script(tmp_path, "exit 0", scontrol_exit=0)
    assert "python" in calls and "scontrol" not in calls and proc.returncode == 0
    proc, calls = _run_job_script(tmp_path / "again", "exit 1", scontrol_exit=0)
    assert proc.returncode == 1 and "scontrol" not in calls  # a failure is not retried


def test_active_states():
    assert is_active("RUNNING") and is_active("PENDING") and is_active("CANCELLED by 1") is False
    assert not is_active(None) and not is_active("COMPLETED")
