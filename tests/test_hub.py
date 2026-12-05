import fnmatch

import huggingface_hub

from senate_train import hub


class FakeApi:
    calls: list = []

    def upload_folder(self, **kw):
        FakeApi.calls.append(kw)
        return type("Info", (), {"commit_url": "https://hf/commit/1"})()

    def file_exists(self, repo, path, repo_type):
        return path == "runs/exists/run.yaml"


def test_upload_never_sends_checkpoints(monkeypatch, tmp_path):
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    url = hub.upload_run(tmp_path, results_repo="org/results", path_in_repo="runs/r1",
                         message="m")
    kw = FakeApi.calls[-1]
    assert url == "https://hf/commit/1" and kw["repo_type"] == "dataset"
    assert kw["path_in_repo"] == "runs/r1"

    def sent(path: str) -> bool:
        allowed = any(fnmatch.fnmatch(path, p) for p in kw["allow_patterns"])
        return allowed and not any(fnmatch.fnmatch(path, p) for p in kw["ignore_patterns"])

    for path in ("metrics.json", "predictions.parquet", "run.yaml", "adapter/adapter_model."
                 "safetensors", "adapter/adapter_config.json", "logs/job.log", "train_log.jsonl"):
        assert sent(path), path
    for path in ("checkpoints/step-000010/optimizer.pt", "evals/step-000010/adapter_model."
                 "safetensors", "predictions/test/part-00000.parquet", "state.json.tmp"):
        assert not sent(path), path


def test_run_exists(monkeypatch):
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    assert hub.run_exists("org/results", "runs/exists")
    assert not hub.run_exists("org/results", "runs/other")


def test_pull_skips_adapters(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: seen.update(kw))
    hub.pull(results_repo="org/results", pattern="S1-*", dest=tmp_path)
    assert seen["allow_patterns"] == ["runs/S1-*/*"] and seen["ignore_patterns"] == ["*/adapter/*"]
    hub.pull(results_repo="org/results", pattern="*", dest=tmp_path, adapters=True)
    assert seen["ignore_patterns"] is None


def test_local_refs(tmp_path):
    assert hub.dataset_snapshot(str(tmp_path), data_repo="x") == (tmp_path.resolve(), "local")
    assert hub.model_snapshot(str(tmp_path)) == (tmp_path.resolve(), "local")
    assert hub.access_problem(str(tmp_path)) is None
