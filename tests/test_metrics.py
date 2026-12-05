from senate_train.metrics import (accuracy, bootstrap_ci, margin_bucket, mcnemar, metrics,
                                  prf, reference_baselines)


def _p(gold, pred, **meta):
    return {"gold": gold, "pred": pred, "correct": gold == pred, "meta": meta}


def test_unweighted_matches_old_keys():
    preds = [_p("Yea", "Yea"), _p("Yea", "Nay"), _p("Nay", "Nay"), _p("Nay", None)]
    m = metrics(preds, ["Yea", "Nay"], train_majority="Yea")
    assert m["accuracy"] == 0.5 and m["unweighted_accuracy"] == 0.5
    assert m["per_label_accuracy"] == {"Yea": 0.5, "Nay": 0.5}
    assert m["macro_accuracy"] == 0.5
    assert m["always_Yea_accuracy"] == 0.5 and m["train_majority_label"] == "Yea"
    assert m["unparsed_rate"] == 0.25 and m["weighted"] is False


def test_weights_change_accuracy():
    preds = [_p("Yea", "Yea", sample_weight=3.0), _p("Nay", "Yea", sample_weight=1.0)]
    assert accuracy(preds) == 0.75
    m = metrics(preds, ["Yea", "Nay"])
    assert m["weighted"] and m["accuracy"] == 0.75 and m["unweighted_accuracy"] == 0.5


def test_prf():
    preds = [_p("Yea", "Yea"), _p("Yea", "Yea"), _p("Nay", "Yea"), _p("Nay", "Nay")]
    r = prf(preds, ["Yea", "Nay"])
    assert abs(r["Yea"]["precision"] - 2 / 3) < 1e-9 and r["Yea"]["recall"] == 1.0
    assert r["Nay"]["precision"] == 1.0 and r["Nay"]["recall"] == 0.5
    assert abs(r["Nay"]["f1"] - 2 / 3) < 1e-9


def test_breaks_and_reference():
    preds = [_p("Yea", "Yea", breaks_with_caucus=False, caucus_majority="Yea", margin=50),
             _p("Nay", "Yea", breaks_with_caucus=True, caucus_majority="Yea", margin=5)]
    m = metrics(preds, ["Yea", "Nay"])
    assert m["accuracy_on_breaks"] == 0.0 and m["accuracy_on_non_breaks"] == 1.0
    assert m["reference"]["party_line"] == 0.5 and m["reference"]["party_line_on_breaks"] == 0.0
    assert set(m["breakdowns"]["margin"]) == {"close (<=10)", "lopsided (>40)"}
    ref = reference_baselines(preds)
    assert ref["always_Yea"] == 0.5


def test_bootstrap_ci_contains_point():
    preds = [_p("Yea", "Yea")] * 70 + [_p("Yea", "Nay")] * 30
    lo, hi = bootstrap_ci(preds, accuracy, n_boot=300)
    assert lo <= 0.7 <= hi and hi - lo < 0.3


def test_mcnemar():
    assert mcnemar([True] * 5, [True] * 5)["p_value"] == 1.0
    r = mcnemar([True] * 20 + [False] * 0, [False] * 20)
    assert r["a_only"] == 20 and r["p_value"] < 1e-5


def test_margin_bucket():
    assert margin_bucket(-3) == "close (<=10)" and margin_bucket(None) is None
