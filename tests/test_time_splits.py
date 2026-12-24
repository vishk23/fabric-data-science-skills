from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

from conftest import FIRST_PERIOD, HORIZON
from time_splits import (
    ForwardPeriodSplit,
    closed_window_mask,
    describe_folds,
    forward_folds,
    period_index,
)

FEATURES = ["signal", "activity", "noise"]


def make_splitter(panel, **kwargs):
    valid = forward_folds(panel["period"], 4, HORIZON)
    return ForwardPeriodSplit(panel["period"], valid, HORIZON, **kwargs)


def test_period_index_accepts_strings_periods_and_timestamps():
    expected = [2023 * 12 + 12, 2024 * 12 + 1]
    for values in (
        ["2023-12", "2024-01"],
        pd.period_range("2023-12", periods=2, freq="M"),
        [pd.Timestamp("2023-12-31"), pd.Timestamp("2024-01-01")],
        [dt.date(2023, 12, 5), dt.date(2024, 1, 5)],
        np.array(["2023-12-02", "2024-01-02"], dtype="datetime64[D]"),
    ):
        assert period_index(values).tolist() == expected


@pytest.mark.parametrize(
    "values", [["2024-13"], ["2024-1"], [None], [pd.Period("2024Q1", freq="Q")], [202401]]
)
def test_period_index_rejects_bad_input(values):
    with pytest.raises((TypeError, ValueError)):
        period_index(values)


def test_closed_window_mask():
    assert closed_window_mask([1, 2, 3, 4], 2, as_of=4).tolist() == [True, True, False, False]


@pytest.mark.parametrize("horizon", [0, 1, 3, 6])
def test_no_training_row_violates_embargo(panel, horizon):
    periods = panel["period"].to_numpy()
    valid = forward_folds(periods, 5, horizon)
    splitter = ForwardPeriodSplit(periods, valid, horizon)
    folds = list(splitter.split(panel))
    assert len(folds) == splitter.get_n_splits() == 5
    for v, (train, test) in zip(valid, folds):
        assert (periods[train] + horizon <= v).all()
        assert (periods[train] < v).all()
        assert (periods[test] == v).all()
        # Nothing allowed is left out.
        assert periods[train].max() == v - max(horizon, 1)


def test_forward_folds_on_short_panel():
    periods = [10, 11, 12, 13, 14]
    assert forward_folds(periods, 10, 3) == [13, 14]
    assert forward_folds(periods, 1, 3) == [14]
    with pytest.raises(ValueError):
        forward_folds(periods, 2, 5)
    with pytest.raises(ValueError):
        forward_folds(periods, 0, 1)


def test_calls_counts_split_invocations(panel):
    splitter = make_splitter(panel)
    assert splitter.calls == 0
    splitter.split(panel)  # counted even if never iterated
    splitter.split(panel[FEATURES].to_numpy())
    describe_folds(splitter)
    assert splitter.calls == 2


def test_fingerprint_detects_shuffled_and_dropped_rows(panel):
    X = panel[FEATURES]
    splitter = make_splitter(panel, fingerprint={"signal": X["signal"].to_numpy()})
    splitter.split(X)
    splitter.split(X.astype("float32"))
    with pytest.raises(ValueError, match="fingerprint"):
        splitter.split(X.sample(frac=1, random_state=1))
    with pytest.raises(ValueError, match="rows"):
        splitter.split(X.iloc[1:])
    with pytest.raises(ValueError, match="missing"):
        splitter.split(X.drop(columns="signal"))
    # Arrays get the row count check only.
    splitter.split(X.to_numpy()[::-1])


def test_fingerprint_must_be_aligned(panel):
    with pytest.raises(ValueError):
        make_splitter(panel, fingerprint={"signal": [1.0, 2.0]})


def test_min_train_rows_and_empty_validation_period(panel):
    with pytest.raises(ValueError, match="training rows"):
        make_splitter(panel, min_train_rows=10**6).split(panel)
    with pytest.raises(ValueError, match="no rows"):
        ForwardPeriodSplit(panel["period"], [FIRST_PERIOD + 500], HORIZON).split(panel)


def test_describe_folds(panel):
    splitter = make_splitter(panel)
    table = describe_folds(splitter, panel["y"])
    assert table["valid_period"].tolist() == splitter.valid_periods
    assert (table["last_train_period"] == table["valid_period"] - HORIZON).all()
    assert (table["valid_rows"] == 300).all()
    first = panel[panel["period"] == splitter.valid_periods[0]]
    assert table["valid_events"].iloc[0] == first["y"].sum()
    assert table["train_rows"].is_monotonic_increasing
    assert "train_events" not in describe_folds(splitter).columns


def test_cross_val_score_uses_splitter(panel):
    X = panel[FEATURES]
    splitter = make_splitter(panel, fingerprint={"signal": X["signal"]})
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        scores = cross_val_score(
            LogisticRegression(), X, panel["y"], cv=splitter, scoring="roc_auc", error_score="raise"
        )
    assert len(scores) == 4
    assert splitter.calls > 0
    assert scores.mean() > 0.55


def test_flaml_uses_custom_splitter(panel):
    flaml = pytest.importorskip("flaml")
    pytest.importorskip("lightgbm")
    X = panel[FEATURES]
    splitter = make_splitter(panel, fingerprint={"signal": X["signal"]})
    automl = flaml.AutoML()
    automl.fit(
        X_train=X,
        y_train=panel["y"],
        task="classification",
        eval_method="cv",
        split_type=splitter,
        n_splits=len(splitter.valid_periods),
        time_budget=15,
        estimator_list=["lgbm"],
        verbose=0,
    )
    assert splitter.calls > 0
    assert automl.best_estimator == "lgbm"
