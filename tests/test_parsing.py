from senate_train.parsing import parse_vote


def test_final_answer_wins_over_earlier_mentions():
    text = "She voted Nay last time, but here... Final answer: Yea"
    assert parse_vote(text) == "Yea"


def test_last_final_answer_and_markdown():
    assert parse_vote("Final answer: Yea\n...on reflection\n**Final Answer:** Nay") == "Nay"
    assert parse_vote("final answer - (aye)") == "Yea"


def test_short_answers():
    assert parse_vote("Yea.") == "Yea"
    assert parse_vote(" Nay") == "Nay"
    assert parse_vote("No") == "Nay"


def test_fallback_last_vote_word_ignores_plain_no():
    text = "There is no reason to oppose; she would vote Yea on this."
    assert parse_vote(text) == "Yea"


def test_unparsable():
    assert parse_vote("") is None
    assert parse_vote("I cannot determine how the senator would vote here.") is None
