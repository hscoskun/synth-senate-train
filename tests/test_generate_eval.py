import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from generate_eval import SYSTEM_COT, USER_COT, prompt_token_ids, to_cot  # noqa: E402

SYS = ("You predict how a specific U.S. senator votes ... Answer with one word: Yea or Nay. "
       "In impeachment trials, Yea means guilty and Nay means not guilty.")


def test_to_cot_rewrites_both_turns():
    msgs = [{"role": "system", "content": SYS},
            {"role": "user", "content": "...\n\nHow does X vote? Answer Yea or Nay."}]
    out = to_cot(msgs)
    assert "one word" not in out[0]["content"] and SYSTEM_COT in out[0]["content"]
    assert "impeachment" in out[0]["content"]
    assert out[1]["content"].endswith(USER_COT) and "How does X vote?" in out[1]["content"]
    assert msgs[0]["content"] == SYS  # input not mutated


def test_to_cot_without_system():
    out = to_cot([{"role": "user", "content": "Q"}])
    assert out[0]["role"] == "system" and out[1]["content"].endswith(USER_COT)


class Tok:
    bos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [int(x) for x in text.split()]}


def test_prompt_token_ids_left_truncates_and_keeps_bos():
    ids, cut = prompt_token_ids("0 5 6 7 8 9", Tok(), 3)
    assert cut and ids == [0, 7, 8, 9]
    ids, cut = prompt_token_ids("0 5 6", Tok(), 10)
    assert not cut and ids == [0, 5, 6]


def test_plain_cot_prompt_matches_senate_train_cli_format():
    from generate_eval import FINAL_CUE, PLAIN_COT_CUE, plain_answer_prompt, plain_cot_prompt

    msgs = [{"role": "system", "content": SYS + " "},
            {"role": "user", "content": "...\n\nHow does X vote? Answer Yea or Nay."}]
    text = plain_cot_prompt(msgs)
    assert text.endswith("\nAnswer:" + PLAIN_COT_CUE)
    assert text.endswith("Answer: Let's think step by step.")
    assert "<|" not in text and "one word" not in text and USER_COT in text
    sys_part, _ = text.split("\n\n", 1)
    assert sys_part == sys_part.strip() and SYSTEM_COT in sys_part
    final = plain_answer_prompt(text, " He is a Democrat, so he votes Yea.\n\n")
    assert final.endswith("votes Yea." + FINAL_CUE) and FINAL_CUE == "\nFinal answer:"
