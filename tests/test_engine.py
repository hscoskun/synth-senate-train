"""Torch engine: exact scoring, loss, resume, checkpoints, deadline, chunked evaluation.

Runs on CPU with a tiny random Llama (no network):
    uv run --with torch==2.13.0 --with transformers==5.17.0 --with peft==0.22.0 \
        --with accelerate==1.15.0 pytest -m torch
"""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from safetensors.torch import load_file  # noqa: E402
from torch_fixtures import build_tiny_model, make_run  # noqa: E402

from senate_train.control import Deadline, StopFlag  # noqa: E402
from senate_train.data import load_split  # noqa: E402
from senate_train.engine import evaluate as evaluate_module  # noqa: E402
from senate_train.engine import score  # noqa: E402
from senate_train.engine.evaluate import evaluate  # noqa: E402
from senate_train.engine.model import load_model, load_tokenizer, rng_state  # noqa: E402
from senate_train.engine.train import latest_checkpoint, save_checkpoint, train  # noqa: E402
from senate_train.files import read_json, read_jsonl  # noqa: E402

pytestmark = pytest.mark.torch
QUIET = {"log": lambda _m: None}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return build_tiny_model(tmp_path_factory.mktemp("tiny"))


@torch.no_grad()
def reference_logprob(model, prompt, cont):
    """Full-sequence logits, no shortcuts."""
    ids = torch.tensor([prompt + cont])
    logp = torch.log_softmax(model(input_ids=ids).logits[0].float(), dim=-1)
    return sum(float(logp[len(prompt) - 1 + j, t]) for j, t in enumerate(cont))


def test_logits_to_keep_matches_full_logits(tiny):
    model = load_model(tiny)
    ids = torch.tensor([[1, 5, 9, 13, 21, 30]])
    full = model(input_ids=ids).logits[0]
    assert torch.allclose(full[-2:], model(input_ids=ids, logits_to_keep=2).logits[0],
                          atol=1e-5)


@pytest.mark.parametrize("choice_ids", [[[5, 6], [7]], [[5], [7]], [[5, 6], [8, 9]],
                                        [[7], [5, 6, 2]]])
def test_choice_scoring_is_exact(tiny, choice_ids):
    model = load_model(tiny)
    plan = score.ChoicePlan(["A", "B"], choice_ids)
    prompt = [1, 11, 12, 13, 14]
    want = [reference_logprob(model, prompt, c) for c in choice_ids]
    assert score.choice_logprobs(model, prompt, plan) == pytest.approx(want, abs=1e-5)
    for g in range(2):
        got = float(score.gold_logprob(model, prompt, plan, g).detach())
        assert got == pytest.approx(want[g], abs=1e-5)
    assert plan.passes == max(1, sum(len(c) > 1 for c in choice_ids))


def test_prefix_choices_are_refused():
    class Tok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": {" Y": [5], " Yea": [5, 6]}[text]}

    with pytest.raises(ValueError, match="prefix"):
        score.make_plan(Tok(), ["Y", "Yea"], "plain")


def test_one_bos(tiny):
    tok = load_tokenizer(tiny)
    for text in ("hello", "<s>hello"):
        ids = score.encode_prompt(tok, text)
        assert ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1


def test_logged_loss_is_the_mean_nll(tmp_path, tiny, toy_dir):
    tok = load_tokenizer(tiny)
    exs = load_split(toy_dir, "train")[:8]
    run = make_run(tmp_path / "run", tiny, toy_dir,
                   extra=("train.lora.dropout=0.0", "train.max_steps=1"))
    base = load_model(tiny)  # a fresh LoRA adapter starts as the identity (B = 0)
    plan = score.make_plan(tok, ["Yea", "Nay"], "plain")
    enc = score.Encoder(tok, "plain")
    first_batch = np.random.default_rng([0, 0]).permutation(len(exs))[:4]
    want = np.mean([-score.choice_logprobs(base, enc.ids(exs[i]), plan)[
        ["Yea", "Nay"].index(exs[i].label)] for i in first_batch])
    res = train(run, model_dir=tiny, tokenizer=tok, train_examples=exs, val_examples=[],
                deadline=Deadline(None), stop=StopFlag(), **QUIET)
    assert res.status == "done" and res.global_step == 1
    assert read_jsonl(run.path("train_log.jsonl"))[0]["loss"] == pytest.approx(want, rel=1e-4)


class StopAfter(StopFlag):
    """Asks to stop after n examples (like Ctrl-C/scancel arriving mid-training)."""

    def __init__(self, n):
        super().__init__()
        self.n, self.seen = n, 0

    @property
    def requested(self):
        self.seen += 1
        if self.seen > self.n:
            self.reason = "test-stop"
        return self.reason is not None


class DeadlineAfter(Deadline):
    """Allows n more steps, then says the time limit is near."""

    def __init__(self, n):
        super().__init__(None)
        self.n, self.calls = n, 0

    def allows(self, seconds):
        self.calls += 1
        return self.calls <= self.n


def _train(run, tiny, exs, val=(), **kw):
    kw.setdefault("deadline", Deadline(None))
    kw.setdefault("stop", StopFlag())
    return train(run, model_dir=tiny, tokenizer=load_tokenizer(tiny), train_examples=exs,
                 val_examples=list(val), **QUIET, **kw)


def test_resume_gives_the_same_adapter(tmp_path, tiny, toy_dir):
    exs = load_split(toy_dir, "train")[:24]  # 6 steps of 4
    extra = ("train.lora.dropout=0.1",)  # dropout uses the RNG: resume must restore it
    a = make_run(tmp_path / "a", tiny, toy_dir, extra=extra)
    assert _train(a, tiny, exs).global_step == 6
    b = make_run(tmp_path / "b", tiny, toy_dir, extra=extra)
    first = _train(b, tiny, exs, stop=StopAfter(12 + 1))  # stops inside step 4
    assert first.status == "interrupted" and first.global_step == 3
    assert latest_checkpoint(b.checkpoints_dir).name == "step-000003"
    second = _train(b, tiny, exs)
    assert second.status == "done" and second.global_step == 6
    wa = load_file(str(a.adapter_dir / "adapter_model.safetensors"))
    wb = load_file(str(b.adapter_dir / "adapter_model.safetensors"))
    assert wa.keys() == wb.keys()
    for k in wa:
        assert torch.allclose(wa[k], wb[k], atol=1e-6), k
    assert any(float(v.abs().sum()) > 0 for k, v in wa.items() if "lora_B" in k)  # it trained


def test_deadline_stop_then_finish(tmp_path, tiny, toy_dir):
    exs = load_split(toy_dir, "train")[:24]
    run = make_run(tmp_path / "r", tiny, toy_dir)
    res = _train(run, tiny, exs, deadline=DeadlineAfter(2))
    assert res.status == "interrupted" and res.reason == "deadline" and res.global_step == 3
    assert _train(run, tiny, exs).global_step == 6


def test_validation_picks_best_and_stops_early(tmp_path, tiny, toy_dir):
    exs, val = load_split(toy_dir, "train")[:24], load_split(toy_dir, "val")
    run = make_run(tmp_path / "r", tiny, toy_dir,
                   extra=("train.evals_per_epoch=3", "train.early_stopping_patience=1"))
    res = _train(run, tiny, exs, val)
    assert res.status == "done" and res.best is not None
    assert sorted(run.evals_dir.glob("step-*")) and (run.adapter_dir / "adapter_config.json").exists()
    info = read_json(run.path("best.json"))
    assert res.best["nll"] == min(e["nll"] for e in info["evals"])
    assert info["evals"][0]["step"] == 0  # validated once before training


def test_half_written_checkpoint_is_ignored(tmp_path, tiny):
    model = load_model(tiny, lora={"r": 4, "alpha": 8, "dropout": 0.0,
                                   "target_modules": "all-linear"}, trainable=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
    root = tmp_path / "ckpt"
    save_checkpoint(root, model, opt, {"global_step": 3}, rng_state())
    (root / "step-000004.tmp").mkdir()  # killed while writing the next one
    assert latest_checkpoint(root).name == "step-000003"
    (root / "step-000005").mkdir()  # renamed but never marked COMPLETE
    (root / "LATEST").write_text("step-000005")
    assert latest_checkpoint(root).name == "step-000003"


def test_evaluate_writes_predictions_and_skips_done_chunks(tmp_path, tiny, toy_dir,
                                                           monkeypatch):
    run = make_run(tmp_path / "r", tiny, toy_dir, "zeroshot", extra=("eval.chunk_size=5",))
    tok = load_tokenizer(tiny)
    splits = {"val": load_split(toy_dir, "val"), "test": load_split(toy_dir, "test")}
    kw = dict(model_dir=tiny, tokenizer=tok, splits=splits, deadline=Deadline(None),
              stop=StopFlag(), **QUIET)
    assert evaluate(run, **kw) == "done"
    pred = pd.read_parquet(run.path("predictions.parquet"))
    assert len(pred) == 24 and set(pred["split"]) == {"val", "test"}
    assert pred["p_yea"].between(0, 1).all()
    assert (pred["pred"] == np.where(pred["logp_yea"] >= pred["logp_nay"], "Yea", "Nay")).all()
    assert {"vote_date", "bioguide_id", "caucus_majority", "prompt_sha1"} <= set(pred.columns)
    (run.predictions_dir / "test" / "part-00001.parquet").unlink()
    calls = []
    real = evaluate_module.choice_logprobs
    monkeypatch.setattr(evaluate_module, "choice_logprobs",
                        lambda *a: calls.append(1) or real(*a))
    assert evaluate(run, **kw) == "done"
    assert len(calls) == 5 and len(pd.read_parquet(run.path("predictions.parquet"))) == 24
