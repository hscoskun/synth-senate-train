import os

import pytest
import yaml

from senate_train.profile import (ProfileError, load_profile, parse_profile, render_template,
                                  run_setup, template_fields, template_names, template_text)

ANSWERS = {"user": "nikolai", "workdir": "/scratch/me/st", "hf_home": "/scratch/me/hf",
           "hf_token_path": "/home/me/.cache/huggingface/token", "account": "m4669_g"}


@pytest.mark.parametrize("name", ["perlmutter", "greatlakes", "dgx-spark", "local"])
def test_templates_render_and_parse(name):
    assert name in template_names()
    fields = template_fields(template_text(name))
    p = parse_profile(yaml.safe_load(render_template(name, {k: ANSWERS[k] for k in fields})))
    assert p.user == "nikolai" and p.machine
    if p.launcher == "slurm":
        assert p.sbatch["account"] and p.max_time_seconds and p.interactive


def test_perlmutter_values():
    p = parse_profile(yaml.safe_load(render_template("perlmutter", ANSWERS)))
    assert p.sbatch == {"account": "m4669_g", "constraint": "gpu", "qos": "shared", "gpus": 1,
                        "cpus-per-task": 32}
    assert p.max_time_seconds == 48 * 3600 and p.charge_per_gpu_hour == 0.25


@pytest.mark.parametrize("data,message", [
    ({"user": "a", "machine": "m", "launcher": "local", "workdir": "/w", "colour": 1}, "unknown"),
    ({"machine": "m", "launcher": "local", "workdir": "/w"}, "missing"),
    ({"user": "a", "machine": "m", "launcher": "pbs", "workdir": "/w"}, "launcher"),
    ({"user": "a", "machine": "m", "launcher": "slurm", "workdir": "/w"}, "sbatch"),
    ({"user": "a", "machine": "m", "launcher": "local", "workdir": "/w", "max_time": "4h"},
     "max_time"),
    ({"user": "a", "machine": "m", "launcher": "local", "workdir": "/w", "gpus": True}, "gpus"),
])
def test_bad_profiles(data, message):
    with pytest.raises(ProfileError, match=message):
        parse_profile(data)


def test_setup_writes_and_refuses_to_overwrite(tmp_path):
    target = tmp_path / "profile.yaml"
    run_setup("greatlakes", {"user": "serra", "workdir": str(tmp_path / "w")}, path=target,
              yes=True)
    p = load_profile(target)
    assert p.user == "serra" and p.sbatch["account"] == "cse595f26_class"
    assert p.sbatch["partition"] == "spgpu" and "http_proxy" in p.setup[0]
    with pytest.raises(ProfileError, match="exists"):
        run_setup("greatlakes", {"user": "x"}, path=target, yes=True)
    run_setup("greatlakes", {"user": "x"}, path=target, yes=True, force=True)
    assert load_profile(target).user == "x"


def test_setup_asks_with_defaults(tmp_path):
    replies = iter(["perlmutter", "nikolai", "", "", "", "m4669_g"])
    target = tmp_path / "profile.yaml"
    run_setup(None, path=target, ask=lambda _prompt: next(replies))
    p = load_profile(target)
    assert p.user == "nikolai" and p.sbatch["account"] == "m4669_g"


def test_apply_env(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HOME", raising=False)
    p = parse_profile({"user": "a", "machine": "m", "launcher": "local", "workdir": str(tmp_path),
                       "hf_home": str(tmp_path / "hf"), "hf_token_path": "~/tok"})
    p.apply_env()
    assert os.environ["HF_HOME"] == str(tmp_path / "hf")
    assert os.environ["HF_TOKEN_PATH"].endswith("tok") and "~" not in os.environ["HF_TOKEN_PATH"]


def test_missing_profile_message(tmp_path):
    with pytest.raises(ProfileError, match="senate-train setup"):
        load_profile(tmp_path / "nope.yaml")
