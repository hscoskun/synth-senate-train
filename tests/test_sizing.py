import pytest

from senate_train.sizing import (Fit, Speed, charge, estimate_run, fit_time, format_time,
                                 gpu_family_of, load_speeds, parse_time, round_up, save_speed,
                                 time_limit)


@pytest.mark.parametrize("text,seconds", [
    ("04:00:00", 4 * 3600), ("48:00:00", 48 * 3600), ("2-00:00:00", 48 * 3600),
    ("30", 1800), ("45:30", 45 * 60 + 30), ("1-12", 36 * 3600), ("1-12:30", 36 * 3600 + 1800),
])
def test_parse_time(text, seconds):
    assert parse_time(text) == seconds


def test_format_and_round():
    assert format_time(3600) == "01:00:00" and format_time(90061) == "1-01:01:01"
    assert round_up(1) == 900 and round_up(901) == 1800 and round_up(1800) == 1800
    with pytest.raises(ValueError):
        parse_time("4h")


def test_fit_recovers_quadratic_and_falls_back():
    L = [1000, 4000, 8000, 12000]
    f = fit_time(L, [0.5 + 1e-4 * x + 2e-9 * x * x for x in L])
    assert f.c == pytest.approx(0.5, abs=1e-6) and f.b == pytest.approx(2e-9, rel=1e-3)
    lin = fit_time([1000, 2000], [1.0, 2.0])
    assert lin.b == 0 and lin(3000) == pytest.approx(3.0)
    assert fit_time([5000], [2.0])(10000) == pytest.approx(4.0)


def test_estimate_and_time_limit():
    s = Speed(key="k", gpu="g", model="m", train=Fit(0, 1e-3, 0), forward=Fit(0, 2e-4, 0),
              load_seconds=100)
    est = estimate_run(s, train_lengths=[1000] * 10, val_lengths=[1000] * 5,
                       eval_lengths=[1000] * 20, epochs=2, evals_per_epoch=4,
                       eval_at_start=True, training=True)
    assert est.train_s == pytest.approx(20.0)        # 2 epochs x 10 x 1 s
    assert est.val_evals_s == pytest.approx(9 * 1.0)  # 9 validations x 5 x 0.2 s
    assert est.final_eval_s == pytest.approx(4.0)
    assert est.total_s == pytest.approx(133.0)
    zs = estimate_run(s, train_lengths=[1000], val_lengths=[1000], eval_lengths=[1000],
                      training=False)
    assert zs.train_s == 0 and zs.val_evals_s == 0
    assert time_limit(3600, 4 * 3600) == (round_up(3600 * 1.3), 1)  # 1:18 -> 1:30
    limit, jobs = time_limit(10 * 3600, 4 * 3600, load_s=300)  # ~3.75 h usable per 4 h job
    assert limit == 4 * 3600 and jobs == 3
    assert time_limit(10 * 3600, None) == (round_up(13 * 3600), 1)
    assert charge(3600 * 4, 1, 0.25) == pytest.approx(1.0)


def test_speeds_roundtrip(tmp_path):
    s = Speed(key="A100|m|r=16|gc=1", gpu="NVIDIA A100-SXM4-80GB", model="m",
              train=Fit(0.1, 1e-3, 1e-9), forward=Fit(0, 2e-4, 0), load_seconds=60)
    save_speed(tmp_path / "t.json", s)
    assert load_speeds(tmp_path / "t.json")["A100|m|r=16|gc=1"].train.b == 1e-9
    assert gpu_family_of("NVIDIA A100-SXM4-80GB") == "A100"
    assert gpu_family_of("NVIDIA A40") == "A40"
    assert gpu_family_of("NVIDIA GB10", "GB10") == "GB10"
