import pytest
from conftest import example, write_rows

from senate_train.data import (DataError, answer_text, check_dataset, iter_split, load_split,
                               prompt_sha1, render_prompt, stratified_sample)


def test_answer_turn_is_dropped(toy_dir):
    ex = next(iter_split(toy_dir, "train"))
    assert [m["role"] for m in ex.messages] == ["system", "user"]
    assert ex.label in ("Yea", "Nay") and ex.senator and ex.split == "train"


def test_toy_dataset_passes_checks(toy_dir):
    report = check_dataset(toy_dir)
    assert report["splits"]["train"]["n"] == 40
    assert report["splits"]["train"]["last_date"] < report["splits"]["val"]["first_date"]


@pytest.mark.parametrize("bad,message", [
    (lambda r: r.update(label="Nay"), "answer turn"),                      # label != answer
    (lambda r: r.update(label="Maybe", messages=r["messages"][:-1] +
                        [{"role": "assistant", "content": "Maybe"}]), "not one of"),
    (lambda r: r["meta"].update(split="test"), "meta.split"),
    (lambda r: r.update(messages=r["messages"][:-1]), "last turn"),        # answer missing
])
def test_checks_catch_bad_rows(tmp_path, bad, message):
    rows = [example(i, "train") for i in range(3)]
    bad(rows[1])
    write_rows(tmp_path, "train", rows)
    with pytest.raises(DataError, match=message):
        check_dataset(tmp_path)


def test_checks_catch_leaks(tmp_path):
    write_rows(tmp_path, "train", [example(1, "train", date="2023-01-01")])
    write_rows(tmp_path, "test", [example(1, "test", date="2024-02-01")])  # same id
    with pytest.raises(DataError, match="both train and test"):
        check_dataset(tmp_path)
    write_rows(tmp_path, "test", [example(2, "test", date="2022-12-31")])  # earlier than train
    with pytest.raises(DataError, match="dates overlap"):
        check_dataset(tmp_path)


def test_duplicate_ids(tmp_path):
    write_rows(tmp_path, "train", [example(1, "train"), example(1, "train")])
    with pytest.raises(DataError, match="duplicate id"):
        check_dataset(tmp_path)


def test_stratified_sample_is_deterministic_and_proportional(tmp_path):
    rows = [example(i, "val", senator="A") for i in range(30)] + \
           [example(i, "val", senator="B") for i in range(30, 40)]
    write_rows(tmp_path, "val", rows)
    exs = load_split(tmp_path, "val")
    a = stratified_sample(exs, 8, seed=1)
    b = stratified_sample(exs, 8, seed=1)
    assert [e.id for e in a] == [e.id for e in b]
    assert sum(e.senator == "A" for e in a) == 6 and sum(e.senator == "B" for e in a) == 2
    assert [e.id for e in a] == sorted([e.id for e in a], key=[x.id for x in exs].index)
    assert [e.id for e in stratified_sample(exs, 8, seed=2)] != [e.id for e in a]


def test_load_split_filters(tmp_path):
    rows = [example(i, "test", senator="A") for i in range(5)] + \
           [example(i, "test", senator="B") for i in range(5, 15)]
    write_rows(tmp_path, "test", rows)
    assert {e.senator for e in load_split(tmp_path, "test", senators=["B"])} == {"B"}
    capped = load_split(tmp_path, "test", max_per_senator=3, seed=0)
    assert sum(e.senator == "B" for e in capped) == 3 and sum(e.senator == "A" for e in capped) == 3
    with pytest.raises(DataError, match="no test examples for senators"):
        load_split(tmp_path, "test", senators=["Z"])


class FakeTok:
    chat_template = "fake"

    def apply_chat_template(self, msgs, add_generation_prompt, tokenize, **kw):
        return "|".join(f"{m['role']}:{m['content']}" for m in msgs) + f"|date={kw.get('date_string')}"


def test_rendering():
    msgs = [{"role": "system", "content": "Sys "}, {"role": "user", "content": " Q?"}]
    assert render_prompt(msgs) == "Sys\n\nQ?\nAnswer:"
    assert answer_text("Yea") == " Yea" and answer_text("Yea", "chat_template") == "Yea"
    chat = render_prompt(msgs, "chat_template", FakeTok(), "2023-07-10")
    assert chat.endswith("date=10 Jul 2023")
    with pytest.raises(DataError, match="no chat template"):
        render_prompt(msgs, "chat_template", object())
    assert prompt_sha1(msgs) == prompt_sha1([dict(m) for m in msgs])
