"""Machine profile (profile.yaml): who you are, where runs live, how jobs are submitted.

One file per machine, written by `senate-train setup` from a template in profiles/.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

from senate_train import DATA_REPO, REPO_ROOT, RESULTS_REPO
from senate_train.sizing import parse_time

TEMPLATES_DIR = REPO_ROOT / "profiles"
PROFILE_ENV = "SENATE_TRAIN_PROFILE"
LAUNCHERS = ("slurm", "local")

_TYPES: dict[str, tuple] = {
    "user": (str,), "machine": (str,), "launcher": (str,), "workdir": (str,),
    "hf_home": (str, type(None)), "hf_token_path": (str, type(None)),
    "gpu_family": (str, type(None)), "max_time": (str, type(None)),
    "charge_per_gpu_hour": (int, float), "charge_unit": (str,), "gpus": (int,),
    "sbatch": (dict, type(None)), "interactive": (str, type(None)), "setup": (list, type(None)),
    "data_repo": (str,), "results_repo": (str,),
}
_REQUIRED = ("user", "machine", "launcher", "workdir")
_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")

FIELD_HELP = {
    "user": "Your name (recorded in every run and upload)",
    "workdir": "Folder for runs, checkpoints and logs",
    "hf_home": "Hugging Face cache folder (the 8B model needs ~16 GB)",
    "hf_token_path": "Hugging Face token file (written by `hf auth login`)",
    "account": "Slurm account to charge",
}


class ProfileError(Exception):
    pass


@dataclass
class Profile:
    user: str
    machine: str
    launcher: str
    workdir: Path
    hf_home: Path | None = None
    hf_token_path: Path | None = None
    gpu_family: str | None = None
    max_time: str | None = None
    charge_per_gpu_hour: float = 1.0
    charge_unit: str = "GPU-hours"
    gpus: int = 1
    sbatch: dict[str, Any] = field(default_factory=dict)
    interactive: str | None = None
    setup: list[str] = field(default_factory=list)
    data_repo: str = DATA_REPO
    results_repo: str = RESULTS_REPO
    path: Path | None = None

    @property
    def runs_dir(self) -> Path:
        return self.workdir / "runs"

    @property
    def cache_dir(self) -> Path:
        return self.workdir / "cache"

    @property
    def max_time_seconds(self) -> int | None:
        return parse_time(self.max_time)

    def apply_env(self) -> None:
        """Point Hugging Face at this machine's cache and token. Call before importing
        huggingface_hub (it reads these variables once, at import)."""
        if self.hf_home:
            os.environ["HF_HOME"] = str(self.hf_home)
        if self.hf_token_path:
            os.environ["HF_TOKEN_PATH"] = str(self.hf_token_path)


def expand_path(value: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(value))))


def profile_path(explicit: str | Path | None = None) -> Path:
    if explicit:
        return Path(explicit)
    if os.environ.get(PROFILE_ENV):
        return Path(os.environ[PROFILE_ENV])
    return REPO_ROOT / "profile.yaml"


def parse_profile(data: Any, path: Path | None = None) -> Profile:
    where = f" in {path}" if path else ""
    if not isinstance(data, dict):
        raise ProfileError(f"profile{where} must be a YAML mapping")
    unknown = sorted(set(data) - set(_TYPES))
    if unknown:
        raise ProfileError(f"unknown profile keys{where}: {unknown}; allowed: {sorted(_TYPES)}")
    missing = [k for k in _REQUIRED if not data.get(k)]
    if missing:
        raise ProfileError(f"missing profile keys{where}: {missing}")
    for key, value in data.items():
        wrong_bool = isinstance(value, bool) and bool not in _TYPES[key]  # bool is an int
        if not isinstance(value, _TYPES[key]) or wrong_bool:
            names = "/".join(t.__name__ for t in _TYPES[key])
            raise ProfileError(f"profile key {key!r}{where} must be {names}, got {value!r}")
    if data["launcher"] not in LAUNCHERS:
        raise ProfileError(f"launcher{where} must be one of {LAUNCHERS}, got {data['launcher']!r}")
    if data.get("max_time"):
        try:
            parse_time(data["max_time"])
        except ValueError as e:
            raise ProfileError(f"max_time{where}: {e}") from None
    if data["launcher"] == "slurm" and not data.get("sbatch"):
        raise ProfileError(f"a slurm profile{where} needs an `sbatch:` section (account, ...)")
    kw = dict(data)
    kw["workdir"] = expand_path(kw["workdir"])
    for key in ("hf_home", "hf_token_path"):
        if kw.get(key):
            kw[key] = expand_path(kw[key])
    kw["sbatch"] = kw.get("sbatch") or {}
    kw["setup"] = [str(s) for s in (kw.get("setup") or [])]
    return Profile(**kw, path=path)


def load_profile(path: str | Path | None = None) -> Profile:
    p = profile_path(path)
    if not p.exists():
        raise ProfileError(f"no profile at {p}. Run `senate-train setup` first "
                           f"(or set {PROFILE_ENV}).")
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ProfileError(f"{p} is not valid YAML: {e}") from None
    return parse_profile(data, p)


# ---- templates and `setup` -------------------------------------------------------------

def template_names() -> list[str]:
    return sorted(p.stem for p in TEMPLATES_DIR.glob("*.yaml"))


def template_text(name: str) -> str:
    path = TEMPLATES_DIR / f"{name}.yaml"
    if not path.exists():
        raise ProfileError(f"unknown template {name!r}; choose from {template_names()}")
    return path.read_text(encoding="utf-8")


def template_fields(text: str) -> list[str]:
    return list(dict.fromkeys(_PLACEHOLDER.findall(text)))


def default_token_path() -> Path:
    """Where `hf auth login` stores the token (same rule as huggingface_hub)."""
    if os.environ.get("HF_TOKEN_PATH"):
        return expand_path(os.environ["HF_TOKEN_PATH"])
    if os.environ.get("HF_HOME"):
        return expand_path(os.environ["HF_HOME"]) / "token"
    return Path.home() / ".cache" / "huggingface" / "token"


def default_answers(template: str) -> dict[str, str]:
    home = Path.home()
    scratch = os.environ.get("SCRATCH")
    base = {
        "user": os.environ.get("USER") or os.environ.get("USERNAME") or "",
        "hf_token_path": str(default_token_path()),
        "workdir": str(home / "senate-train-work"),
        "hf_home": str(home / ".cache" / "huggingface"),
        "account": os.environ.get("SBATCH_ACCOUNT", ""),
    }
    if template == "perlmutter" and scratch:
        base.update(workdir=f"{scratch}/senate-train", hf_home=f"{scratch}/hf")
    if template == "greatlakes":
        base["account"] = "cse595f26_class"
    return base


def _yaml_single_quoted(value: str) -> str:
    return value.replace("'", "''")


def render_template(name: str, answers: dict[str, str]) -> str:
    text = template_text(name)
    missing = [f for f in template_fields(text) if not answers.get(f)]
    if missing:
        raise ProfileError(f"no value for {missing}")
    return _PLACEHOLDER.sub(lambda m: _yaml_single_quoted(str(answers[m.group(1)])), text)


def run_setup(template: str | None = None, answers: dict[str, str] | None = None,
              path: str | Path | None = None, yes: bool = False, force: bool = False,
              ask: Callable[[str], str] = input) -> Path:
    """Write profile.yaml from a template, asking for each value (defaults in brackets)."""
    names = template_names()
    if template is None:
        if yes:
            raise ProfileError(f"--template is required with --yes; choose from {names}")
        template = ask(f"Machine template {names}: ").strip()
    text = template_text(template)
    given = {k: v for k, v in (answers or {}).items() if v}
    defaults = default_answers(template)
    values: dict[str, str] = {}
    for name in template_fields(text):
        if name in given:
            values[name] = given[name]
            continue
        default = defaults.get(name, "")
        if yes:
            values[name] = default
        else:
            reply = ask(f"{FIELD_HELP.get(name, name)} [{default}]: ").strip()
            values[name] = reply or default
    for key in ("workdir", "hf_home", "hf_token_path"):
        if values.get(key):
            values[key] = str(expand_path(values[key]))
    rendered = render_template(template, values)
    target = profile_path(path)
    parse_profile(yaml.safe_load(rendered), target)  # validate before writing
    if target.exists() and not force:
        if yes or ask(f"{target} exists. Overwrite? [y/N]: ").strip().lower() != "y":
            raise ProfileError(f"{target} exists; not overwritten (use --force)")
    target.write_text(rendered, encoding="utf-8")
    return target
