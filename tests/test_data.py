import json

from senate_train.data import format_answer, format_prompt, label_counts, load_split


def _write(tmp_path, split, rows):
    with open(tmp_path / f"{split}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_load_split_local(tmp_path):
    _write(tmp_path, "train", [{"question": "Vote on S.1?", "answer": "Yea "},
                               {"question": "Vote on S.2?", "answer": "Nay"}])
    rows = load_split(str(tmp_path), "train")
    assert [r["answer"] for r in rows] == ["Yea", "Nay"]
    assert rows[0]["id"] == 0
    assert label_counts(rows) == {"Yea": 1, "Nay": 1}


def test_custom_fields(tmp_path):
    _write(tmp_path, "test", [{"id": "v1", "prompt": "p", "label": "Nay"}])
    rows = load_split(str(tmp_path), "test", "prompt", "label")
    assert rows == [{"id": "v1", "prompt": "p", "answer": "Nay"}]


def test_plain_format():
    assert format_prompt("Q?") == "Q?\nAnswer:"
    assert format_answer("Yea") == " Yea"
    assert format_answer("Yea", chat_template=True) == "Yea"
