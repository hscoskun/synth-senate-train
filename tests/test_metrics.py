import math

import pandas as pd
import pytest

from senate_train.metrics import (auc, best_threshold, compute_metrics, dataset_baselines,
                                  split_metrics, summary_row)


def frame():
    # gold, pred, p_yea, caucus_majority, senator
    rows = [("Yea", "Yea", 0.9, "Yea", "A"), ("Yea", "Yea", 0.8, "Yea", "A"),
            ("Nay", "Yea", 0.6, "Yea", "A"),   # actual break (gold != caucus), missed
            ("Nay", "Nay", 0.2, "Nay", "B"), ("Yea", "Nay", 0.4, "Nay", "B"),   # break, missed
            ("Nay", "Nay", 0.1, "Yea", "B"),   # actual break, caught
            ("Yea", "Nay", 0.3, "tie", "B")]   # caucus tie: not a break either way
    df = pd.DataFrame(rows, columns=["gold", "pred", "p_yea", "caucus_majority", "bioguide_id"])
    df["split"] = "test"
    return df


def test_split_metrics_hand_computed():
    m = split_metrics(frame())
    assert m["n"] == 7
    assert m["accuracy"] == pytest.approx(4 / 7)
    assert m["recall_yea"] == pytest.approx(2 / 4) and m["recall_nay"] == pytest.approx(2 / 3)
    assert m["balanced_accuracy"] == pytest.approx((2 / 4 + 2 / 3) / 2)
    p_gold = [0.9, 0.8, 0.4, 0.8, 0.4, 0.9, 0.3]
    assert m["nll"] == pytest.approx(-sum(math.log(p) for p in p_gold) / 7)
    b = m["breaks"]
    assert b["n"] == 3 and b["accuracy_on_breaks"] == pytest.approx(1 / 3)
    # predicted breaks (pred != caucus, ties excluded): rows 3 (Yea vs Yea? no) ... computed:
    # row3: pred Yea, cm Yea -> no; row5: pred Nay, cm Nay -> no; row6: pred Nay, cm Yea -> yes
    assert b["precision"] == pytest.approx(1.0) and b["recall"] == pytest.approx(1 / 3)
    assert b["predicted_rate"] == pytest.approx(1 / 6) and b["actual_rate"] == pytest.approx(3 / 6)
    base = m["baselines"]
    assert base["always_yea"] == pytest.approx(4 / 7)
    # B2 predicts caucus majority, ties -> Yea: Y,Y,Y,N,N,Y,Y vs gold Y,Y,N,N,Y,N,Y -> 4 right
    assert base["caucus_majority"] == pytest.approx(4 / 7)


def test_auc():
    assert auc([True, True, False, False], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert auc([True, False], [0.5, 0.5]) == 0.5
    assert auc([True, True], [0.1, 0.2]) is None


def test_threshold_tuning_on_val():
    val = pd.DataFrame({"gold": ["Yea", "Yea", "Nay", "Nay"], "p_yea": [0.95, 0.9, 0.85, 0.8]})
    t, b = best_threshold(val)
    assert 0.85 < t <= 0.9 and b == 1.0  # a model leaning to Yea gets a higher threshold


def test_compute_metrics_json_safe_and_by_senator():
    df = frame()
    val = df.copy()
    val["split"] = "val"
    m = compute_metrics(pd.concat([val, df]))
    assert set(m["splits"]) == {"val", "test"} and m["tuned_threshold"]["threshold"]
    assert set(m["by_senator"]) == {"A", "B"} and m["by_senator"]["A"]["n"] == 3
    one = compute_metrics(df[df["gold"] == "Yea"])  # one class only: auc undefined -> None
    assert one["splits"]["test"]["auc"] is None
    row = summary_row("r", m)
    assert row["n"] == 7 and row["B1_always_yea"] == pytest.approx(4 / 7)


def test_dataset_baselines():
    rows = [{"bioguide_id": "A", "gold": "Yea", "caucus_majority": "Yea"},
            {"bioguide_id": "A", "gold": "Nay", "caucus_majority": "Yea"},
            {"bioguide_id": "B", "gold": "Nay", "caucus_majority": "Nay"}]
    t = dataset_baselines(rows).set_index("senator")
    assert t.loc["A", "break_rate"] == 0.5 and t.loc["A", "B2_caucus"] == 0.5
    assert t.loc["ALL", "n_test"] == 3 and t.loc["B", "B1_always_yea"] == 0.0
