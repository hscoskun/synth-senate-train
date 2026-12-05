import pytest

from senate_train.recipes import RecipeError, config_hash, resolve, run_id


def test_shipped_recipes_resolve():
    lora = resolve("lora")
    assert lora["model"] == "meta-llama/Llama-3.1-8B" and lora["prompt_format"] == "plain"
    assert lora["train"]["epochs"] == 2 and lora["train"]["select_by"] == "val_nll"
    assert resolve("zeroshot")["train"] is None
    assert resolve("smoke")["model"].startswith("Qwen/")
    assert resolve("smoke")["train"]["lr"] == lora["train"]["lr"]  # inherited
    assert len(resolve("g1")["eval"]["senators"]) == 6


def test_overrides_are_typed():
    r = resolve("lora", ["train.lr=1e-4", "train.epochs=1", "eval.senators=C001035,B001261",
                         "train.lora.r=8", "train.max_steps=5"])
    assert r["train"]["lr"] == 1e-4 and isinstance(r["train"]["lr"], float)
    assert r["train"]["epochs"] == 1 and r["train"]["lora"]["r"] == 8
    assert r["eval"]["senators"] == ["C001035", "B001261"] and r["train"]["max_steps"] == 5


@pytest.mark.parametrize("override,message", [
    ("train.epocs=1", "unknown recipe keys"),
    ("train.epochs=two", "must be int"),
    ("train.select_by=loss", "must be one of"),
    ("prompt_format=chatml", "must be one of"),
    ("train.epochs=0", ">= 1"),
    ("model=null", "cannot be null"),
    ("nonsense", "key=value"),
])
def test_bad_overrides_fail(override, message):
    with pytest.raises(RecipeError, match=message):
        resolve("lora", [override])


def test_no_training_settings_on_zeroshot():
    with pytest.raises(RecipeError, match="no training"):
        resolve("zeroshot", ["train.epochs=1"])


def test_run_ids_and_hashes():
    assert run_id("S1-x", "lora", 0) == "S1-x__lora__s0"
    assert run_id("S1-x", "zeroshot", None) == "S1-x__zeroshot"
    assert run_id("S1-x", "lora", 1, "1ep") == "S1-x__lora__s1__1ep"
    with pytest.raises(RecipeError):
        run_id("S1-x", "lora", 0, "bad tag")
    base = resolve("lora")
    assert config_hash("d", "lora", base, 0) == config_hash("d", "lora", resolve("lora"), 0)
    assert config_hash("d", "lora", base, 0) != config_hash("d", "lora", base, 1)
    assert config_hash("d", "lora", base, 0) != \
        config_hash("d", "lora", resolve("lora", ["train.lr=1e-4"]), 0)
