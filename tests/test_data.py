import json

from senate_train.data import format_answer, format_prompt, label_counts, load_split


def _write(tmp_path, split, rows):
    with open(tmp_path / f"{split}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


class FakeTok:
    def apply_chat_template(self, msgs, add_generation_prompt, tokenize):
        return "|".join(f"{m['role']}:{m['content']}" for m in msgs) + "|assistant:"


def test_make_dataset_format(tmp_path):
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
            {"role": "assistant", "content": "Yea"}]
    _write(tmp_path, "train", [{"id": "v1:X", "messages": msgs, "label": "Yea",
                                "meta": {"party": "R"}}])
    rows = load_split(str(tmp_path), "train")
    r = rows[0]
    assert r["answer"] == "Yea" and r["meta"] == {"party": "R"} and r["id"] == "v1:X"
    assert [m["role"] for m in r["prompt"]] == ["system", "user"]  # answer turn removed
    text = format_prompt(r["prompt"], FakeTok())
    assert "Yea" not in text and text.endswith("|assistant:")


def test_plain_format(tmp_path):
    _write(tmp_path, "test", [{"question": "Q?", "answer": "Nay "}])
    rows = load_split(str(tmp_path), "test", "question", "answer")
    assert rows[0]["answer"] == "Nay" and rows[0]["id"] == 0 and rows[0]["meta"] is None
    assert label_counts(rows) == {"Nay": 1}
    assert format_prompt("Q?") == "Q?\nAnswer:"
    assert format_answer("Yea") == " Yea"
    assert format_answer("Yea", chat_template=True) == "Yea"


def test_render_plain_matches_senate_train_cli():
    from senate_train.data import render_plain

    msgs = [{"role": "system", "content": " S \n"}, {"role": "user", "content": "U\n"}]
    assert render_plain(msgs) == "S\n\nU\nAnswer:"
    assert render_plain("Q") == "Q\nAnswer:"
    assert format_answer("Yea") == " Yea"
