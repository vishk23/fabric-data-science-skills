from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from eval_metrics import (
    calibration_table,
    cluster_bootstrap,
    concentration_check,
    first_alert_dedup,
    paired_cluster_bootstrap,
    top_k_capture,
)


def auc(df: pd.DataFrame) -> float:
    return roc_auc_score(df["y"], df["signal"])


def event_rate(df: pd.DataFrame) -> float:
    return float(df["y"].mean())


def test_top_k_capture():
    y = [1, 0, 1, 0, 0, 0, 0, 0, 0, 1]
    score = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]
    result = top_k_capture(y, score, 0.3)
    assert result["n_listed"] == 3
    assert result["events_caught"] == 2 and result["events_total"] == 3
    assert result["capture_rate"] == pytest.approx(2 / 3)
    assert result["lift"] == pytest.approx((2 / 3) / 0.3)
    assert top_k_capture(y, score, 1.0)["lift"] == pytest.approx(1.0)
    assert np.isnan(top_k_capture([0, 0], [1, 2], 0.5)["lift"])
    with pytest.raises(ValueError):
        top_k_capture(y, score, 0)
    with pytest.raises(ValueError):
        top_k_capture([0, 1], [np.nan, 1], 0.5)


def test_top_k_capture_breaks_ties_by_input_order():
    assert top_k_capture([1, 0, 0, 0], [5, 5, 5, 5], 0.25)["events_caught"] == 1
    assert top_k_capture([0, 0, 0, 1], [5, 5, 5, 5], 0.25)["events_caught"] == 0


def test_cluster_bootstrap_contains_estimate_and_is_reproducible(panel):
    first = cluster_bootstrap(auc, panel, "entity_id", n_boot=200, seed=7)
    assert first["low"] <= first["estimate"] <= first["high"]
    assert first["low"] < first["high"]
    assert first["n_entities"] == 300 and first["n_valid"] == 200
    assert cluster_bootstrap(auc, panel, "entity_id", n_boot=200, seed=7) == first
    other = cluster_bootstrap(auc, panel, "entity_id", n_boot=200, seed=8)
    assert (other["low"], other["high"]) != (first["low"], first["high"])


def test_cluster_bootstrap_moves_whole_entities():
    df = pd.DataFrame({"entity_id": ["a", "b", "c"] * 4, "x": range(12)})

    def rows_per_entity_are_multiples_of_four(sample):
        assert (sample["entity_id"].value_counts() % 4 == 0).all()
        assert len(sample) == len(df)
        return 1.0

    cluster_bootstrap(rows_per_entity_are_multiples_of_four, df, "entity_id", n_boot=20)


def test_paired_bootstrap(panel):
    same = paired_cluster_bootstrap(auc, auc, panel, "entity_id", n_boot=100)
    assert same["estimate"] == same["low"] == same["high"] == 0.0

    def noise_auc(df):
        return roc_auc_score(df["y"], df["noise"])

    better = paired_cluster_bootstrap(auc, noise_auc, panel, "entity_id", n_boot=100)
    assert better["low"] > 0
    assert better["estimate"] == pytest.approx(better["estimate_a"] - better["estimate_b"])


def test_calibration_table_quantile_and_uniform():
    rng = np.random.default_rng(3)
    prob = rng.random(5000)
    y = (rng.random(5000) < prob).astype(int)
    for strategy in ("quantile", "uniform"):
        result = calibration_table(y, prob, n_bins=10, strategy=strategy)
        table = result["table"]
        assert len(table) == 10 and table["count"].sum() == 5000
        assert np.allclose(table["mean_predicted"], table["observed_rate"], atol=0.08)
        assert result["observed_over_expected"] == pytest.approx(y.sum() / prob.sum())
    assert (calibration_table(y, prob)["table"]["count"] == 500).all()


def test_calibration_table_with_ties_and_bad_input():
    table = calibration_table([0, 1, 0, 1], [0.2] * 4)["table"]
    assert table["count"].tolist() == [4] and table["observed_rate"].tolist() == [0.5]
    assert np.isnan(calibration_table([0, 1], [0, 0])["observed_over_expected"])
    with pytest.raises(ValueError):
        calibration_table([0, 1], [0.5, 1.5])
    with pytest.raises(ValueError):
        calibration_table([0, 1], [0.5, 0.5], strategy="other")


def test_concentration_check_exposes_a_dominant_entity():
    df = pd.DataFrame(
        {"entity_id": np.arange(50), "value": 1.0, "flag": 0},
    )
    df.loc[0, ["value", "flag"]] = [1000.0, 1]

    def value_weighted_flag_rate(d):
        return float((d["value"] * d["flag"]).sum() / d["value"].sum())

    result = concentration_check(df, "value", "entity_id", value_weighted_flag_rate)
    assert result["dropped"].tolist() == [0, 1, 10]
    assert result["metric"].iloc[0] > 0.9
    assert result["metric"].iloc[1] == 0.0
    assert result["change"].iloc[1] < -0.9
    assert result["value_share_removed"].iloc[1] == pytest.approx(1000 / 1049)


def test_concentration_check_on_panel(panel):
    result = concentration_check(panel, "value", "entity_id", event_rate, drop_top=(1, 10, 1000))
    assert result["n_entities_removed"].tolist() == [0, 1, 10, 300]
    assert result["value_share_removed"].is_monotonic_increasing
    assert np.isnan(result["metric"].iloc[-1])


def test_first_alert_dedup():
    df = pd.DataFrame(
        {
            "entity_id": ["a", "a", "a", "b", "b", "c"],
            "period": [3, 1, 2, 1, 2, 1],
            "flag": [1, 0, 1, 1, 1, 0],
        },
        index=[10, 11, 12, 13, 14, 15],
    )
    result = first_alert_dedup(df, "entity_id", "period", "flag")
    assert result.index.tolist() == [12, 13]
    assert list(result.columns) == list(df.columns)
    assert first_alert_dedup(df.assign(flag=False), "entity_id", "period", "flag").empty
    with pytest.raises(ValueError):
        first_alert_dedup(df.assign(flag=2), "entity_id", "period", "flag")
