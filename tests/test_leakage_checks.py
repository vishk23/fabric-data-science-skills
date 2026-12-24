from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from conftest import FIRST_PERIOD, HORIZON, N_PERIODS
from leakage_checks import (
    check_entity_overlap,
    check_forward_only,
    check_label_windows_closed,
    run_all,
    shuffled_label_baseline,
    single_feature_scan,
)
from time_splits import ForwardPeriodSplit, forward_folds

FEATURES = ["signal", "activity", "noise"]
AS_OF = FIRST_PERIOD + N_PERIODS - 1 + HORIZON


def logistic(X_tr, y_tr, X_va):
    return LogisticRegression().fit(X_tr, y_tr).predict_proba(X_va)[:, 1]


def test_check_forward_only():
    good = check_forward_only([1, 2, 3], [6, 7], horizon=3)
    assert good["ok"] and good["gap"] == 3
    assert not check_forward_only([1, 2, 4], [6, 7], horizon=3)["ok"]
    assert not check_forward_only([1, 2], [2, 3], horizon=0)["ok"]


def test_check_entity_overlap():
    result = check_entity_overlap([1, 1, 2, 3], [2, 3, 3, 4])
    assert result["ok"] is True
    assert result["n_overlap"] == 2 and result["n_test_entities"] == 3
    assert result["share_of_test"] == pytest.approx(2 / 3)
    assert result["note"]
    with pytest.raises(ValueError):
        check_entity_overlap([1], [])


def test_single_feature_scan_flags_only_the_leak(panel):
    X = panel[FEATURES + ["leaky"]].copy()
    X["inverted_leak"] = -X["leaky"]
    X.loc[X.index[::7], "leaky"] = np.nan
    X["constant"] = 1.0
    X["text"] = "a"
    X["empty"] = np.nan
    result = single_feature_scan(X, panel["y"])
    assert not result["ok"]
    assert result["flagged"] == ["leaky", "inverted_leak"]
    assert all(0.5 <= result["auc"][name] < 0.95 for name in FEATURES)
    assert set(result["skipped"]) == {"constant", "text", "empty"}
    assert single_feature_scan(panel[FEATURES], panel["y"])["ok"]


def test_single_feature_scan_with_nothing_to_scan_is_not_ok(panel):
    X = panel[["entity_id"]].assign(entity_id="x")
    assert not single_feature_scan(X, panel["y"])["ok"]


def test_check_label_windows_closed(panel):
    assert check_label_windows_closed(panel["period"], HORIZON, AS_OF)["ok"]
    result = check_label_windows_closed(panel["period"], HORIZON, AS_OF - 1)
    assert not result["ok"] and result["n_open"] == 300


def make_splitter(panel):
    valid = forward_folds(panel["period"], 3, HORIZON)
    return ForwardPeriodSplit(panel["period"], valid, HORIZON)


def test_shuffled_label_baseline_is_near_half_and_reproducible(panel):
    args = (logistic, panel[FEATURES], panel["y"], panel["period"], make_splitter(panel))
    result = shuffled_label_baseline(*args, n_iter=5, seed=0)
    assert result["ok"], result
    assert result["n_fits_scored"] == 15
    assert shuffled_label_baseline(*args, n_iter=5, seed=0)["mean_auc"] == result["mean_auc"]


def test_shuffled_label_baseline_catches_shared_rows(panel):
    class Overlapping:
        def split(self, X, y=None, groups=None):
            every = np.arange(len(X))
            yield every, every[:600]

    def memorise(X_tr, y_tr, X_va):
        seen = dict(zip(X_tr[:, 0], y_tr))
        return np.array([seen.get(v, 0.5) for v in X_va[:, 0]])

    result = shuffled_label_baseline(
        memorise, panel[["signal"]].to_numpy(), panel["y"], panel["period"], Overlapping(), n_iter=2
    )
    assert not result["ok"] and result["mean_auc"] == 1.0


def test_run_all(panel):
    periods = panel["period"]
    test_period = FIRST_PERIOD + N_PERIODS - 1
    train = periods <= test_period - HORIZON
    test = periods == test_period
    results = run_all(
        periods[train],
        periods[test],
        HORIZON,
        train_entities=panel.loc[train, "entity_id"],
        test_entities=panel.loc[test, "entity_id"],
        X=panel[FEATURES],
        y=panel["y"],
        periods=periods,
        as_of=AS_OF,
        fit_predict=logistic,
        splitter=make_splitter(panel),
        n_iter=2,
    )
    assert [r["check"] for r in results] == [
        "forward_only",
        "entity_overlap",
        "single_feature_scan",
        "label_windows_closed",
        "shuffled_label_baseline",
    ]
    assert all(isinstance(r["ok"], bool) for r in results)
    assert [r["check"] for r in run_all([1], [5], 3)] == ["forward_only"]
    with pytest.raises(ValueError):
        run_all([1], [5], 3, train_entities=[1])
    with pytest.raises(ValueError):
        run_all([1], [5], 3, as_of=9)
