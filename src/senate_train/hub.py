"""Hugging Face: datasets and models in, results out.

huggingface_hub is imported inside functions: the CLI first points HF_HOME/HF_TOKEN_PATH at
the profile's cache and token, and the library reads them once, at import.
"""

from __future__ import annotations

import json
from pathlib import Path

# Model files we need. Skips e.g. Llama's original/consolidated.00.pth (another 16 GB).
TOKENIZER_FILES = ["*.json", "*.txt", "*.model", "*.tiktoken", "*.jinja"]
MODEL_FILES = TOKENIZER_FILES + ["*.safetensors"]
# What a run uploads (checkpoints/ and evals/ stay local; prediction chunks are merged).
UPLOAD_ALLOW = ["*.yaml", "*.json", "*.jsonl", "*.parquet", "*.sh", "adapter/*", "logs/*"]
UPLOAD_IGNORE = ["checkpoints/*", "evals/*", "predictions/*", "*.tmp", ".continue"]


class HubError(Exception):
    pass


def is_local(ref: str) -> bool:
    return Path(ref).expanduser().is_dir()


def _snapshot_sha(root: str | Path) -> str:
    # cache layout: .../snapshots/<commit sha>
    return Path(root).name


def dataset_snapshot(name: str, *, data_repo: str, revision: str | None = None,
                     local_only: bool = False) -> tuple[Path, str]:
    """(folder with train/val/test.jsonl, commit sha). `name` may also be a local folder."""
    if is_local(name):
        return Path(name).expanduser().resolve(), "local"
    from huggingface_hub import snapshot_download

    root = snapshot_download(repo_id=data_repo, repo_type="dataset", revision=revision,
                             allow_patterns=[f"datasets/{name}/*"], local_files_only=local_only)
    folder = Path(root) / "datasets" / name
    if not folder.is_dir():
        raise HubError(f"dataset {name!r} not found in {data_repo} "
                       "(see `senate-train datasets`)")
    return folder, _snapshot_sha(root)


def model_snapshot(model: str, *, revision: str | None = None, local_only: bool = False,
                   weights: bool = True) -> tuple[Path, str]:
    """(local folder with config, tokenizer and, unless weights=False, the weights; sha)."""
    if is_local(model):
        return Path(model).expanduser().resolve(), "local"
    from huggingface_hub import snapshot_download

    root = snapshot_download(repo_id=model, revision=revision,
                             allow_patterns=MODEL_FILES if weights else TOKENIZER_FILES,
                             local_files_only=local_only)
    return Path(root), _snapshot_sha(root)


def list_datasets(data_repo: str) -> list[str]:
    from huggingface_hub import HfApi
    from huggingface_hub.hf_api import RepoFolder

    entries = HfApi().list_repo_tree(data_repo, repo_type="dataset", path_in_repo="datasets")
    return sorted(e.path.split("/")[-1] for e in entries if isinstance(e, RepoFolder))


def dataset_file(name: str, filename: str, *, data_repo: str) -> Path:
    if is_local(name):
        return Path(name).expanduser() / filename
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(data_repo, f"datasets/{name}/{filename}", repo_type="dataset"))


def dataset_meta(name: str, *, data_repo: str) -> dict:
    path = dataset_file(name, "meta.json", data_repo=data_repo)
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else {}


def access_problem(repo_id: str, repo_type: str = "model") -> str | None:
    """None if we can read the repo; otherwise a one-line reason (gated, missing, no login)."""
    if repo_type == "model" and is_local(repo_id):
        return None
    try:
        from huggingface_hub import auth_check
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

        auth_check(repo_id, repo_type=repo_type)
        return None
    except GatedRepoError:
        return (f"no access to the gated {repo_id}: request it on "
                f"https://huggingface.co/{repo_id}")
    except RepositoryNotFoundError:
        return f"{repo_id} not found, or your token cannot see it"
    except Exception as e:  # network, bad token, ...
        return f"cannot check {repo_id}: {type(e).__name__}: {e}"


def whoami() -> dict:
    from huggingface_hub import HfApi

    return HfApi().whoami()


def run_exists(results_repo: str, path_in_repo: str) -> bool:
    from huggingface_hub import HfApi

    try:
        return HfApi().file_exists(results_repo, f"{path_in_repo}/run.yaml", repo_type="dataset")
    except Exception:
        return False


def upload_run(run_dir: Path, *, results_repo: str, path_in_repo: str, message: str) -> str:
    from huggingface_hub import HfApi

    info = HfApi().upload_folder(repo_id=results_repo, repo_type="dataset",
                                 folder_path=str(run_dir), path_in_repo=path_in_repo,
                                 allow_patterns=UPLOAD_ALLOW, ignore_patterns=UPLOAD_IGNORE,
                                 commit_message=message)
    return str(getattr(info, "commit_url", info))


def pull(*, results_repo: str, pattern: str, dest: Path, adapters: bool = False,
         folder: str = "runs") -> Path:
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=results_repo, repo_type="dataset", local_dir=str(dest),
                      allow_patterns=[f"{folder}/{pattern}/*"],
                      ignore_patterns=None if adapters else ["*/adapter/*"])
    return Path(dest)
