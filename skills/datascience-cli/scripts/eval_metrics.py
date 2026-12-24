"""Evaluation metrics for entity-by-period panels.

Rows of one entity are correlated, so uncertainty is estimated by resampling
entities, not rows.

Self-contained: needs numpy and pandas, and can be pasted into a notebook cell.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

Metric = Callable[[pd.DataFrame], float]


def _binary(y: Any) -> np.ndarray:
    arr = np.asarray(y)
    if arr.ndim != 1 or arr.size == 0 or pd.isna(arr).any() or not np.isin(arr, [0, 1]).all():
        raise ValueError("y must be a non-empty one-dimensional array of 0 and 1")
    return arr.astype(int)


def top_k_capture(y: Any, score: Any, k_frac: float) -> dict:
    """Events caught in the top `k_frac` of rows ranked by score, highest first.

    Lists ceil(k_frac * n) rows. Ties are broken by input order (stable sort):
    of two equal scores the earlier row is listed first, so do not pass rows
    pre-sorted by label. lift is precision in the list divided by the base
    rate; capture_rate and lift are NaN when there are no events. Missing
    scores raise.
    """
    labels = _binary(y)
    scores = np.asarray(score, dtype=float)
    if scores.shape != labels.shape:
        raise ValueError("y and score have different lengths")
    if np.isnan(scores).any():
        raise ValueError("score contains missing values")
    if not 0 < k_frac <= 1:
        raise ValueError("k_frac must be in (0, 1]")
    n = labels.size
    n_listed = max(1, int(np.ceil(k_frac * n - 1e-9)))
    order = np.argsort(-scores, kind="stable")
    caught = int(labels[order[:n_listed]].sum())
    total = int(labels.sum())
    return {
        "k_frac": k_frac,
        "n_listed": n_listed,
        "events_caught": caught,
        "events_total": total,
        "capture_rate": caught / total if total else float("nan"),
        "lift": (caught / n_listed) / (total / n) if total else float("nan"),
    }


def _resamples(df: pd.DataFrame, entity_col: str, n_boot: int, seed: int):
    """Yield n_boot frames, each drawing whole entities with replacement."""
    codes, uniques = pd.factorize(df[entity_col])
    if len(uniques) == 0 or (codes < 0).any():
        raise ValueError(f"{entity_col!r} is empty or has missing values")
    order = np.argsort(codes, kind="stable")
    rows = np.split(order, np.cumsum(np.bincount(codes))[:-1])
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        drawn = rng.integers(0, len(uniques), size=len(uniques))
        yield df.iloc[np.concatenate([rows[i] for i in drawn])].reset_index(drop=True)


def _interval(values: list, ci: float) -> tuple[float, float, int]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError("the metric was not finite on any resample")
    tail = (1.0 - ci) / 2.0 * 100.0
    low, high = np.percentile(arr, [tail, 100.0 - tail])
    return float(low), float(high), int(arr.size)


def cluster_bootstrap(
    metric_fn: Metric,
    df: pd.DataFrame,
    entity_col: str,
    n_boot: int = 1000,
    seed: int = 0,
    ci: float = 0.95,
) -> dict:
    """Point estimate and percentile interval, resampling entities.

    All rows of a drawn entity move together. An entity drawn twice appears
    twice under the same id, so a `metric_fn` that groups by entity will merge
    the copies. Resamples where the metric is not finite are left out; `n_valid`
    says how many were used. Exceptions from `metric_fn` propagate. The same
    seed and input give the same interval.
    """
    if not 0 < ci < 1:
        raise ValueError("ci must be in (0, 1)")
    values = [float(metric_fn(sample)) for sample in _resamples(df, entity_col, n_boot, seed)]
    low, high, n_valid = _interval(values, ci)
    return {
        "estimate": float(metric_fn(df)),
        "low": low,
        "high": high,
        "ci": ci,
        "n_boot": n_boot,
        "n_valid": n_valid,
        "n_entities": int(df[entity_col].nunique()),
    }


def paired_cluster_bootstrap(
    metric_fn_a: Metric,
    metric_fn_b: Metric,
    df: pd.DataFrame,
    entity_col: str,
    n_boot: int = 1000,
    seed: int = 0,
    ci: float = 0.95,
) -> dict:
    """Interval for metric_a - metric_b, both computed on the same resamples.

    Resamples entities as cluster_bootstrap does. Also returns both point
    estimates.
    """
    if not 0 < ci < 1:
        raise ValueError("ci must be in (0, 1)")
    differences = [
        float(metric_fn_a(sample)) - float(metric_fn_b(sample))
        for sample in _resamples(df, entity_col, n_boot, seed)
    ]
    low, high, n_valid = _interval(differences, ci)
    a, b = float(metric_fn_a(df)), float(metric_fn_b(df))
    return {
        "estimate": a - b,
        "estimate_a": a,
        "estimate_b": b,
        "low": low,
        "high": high,
        "ci": ci,
        "n_boot": n_boot,
        "n_valid": n_valid,
        "n_entities": int(df[entity_col].nunique()),
    }


def calibration_table(y: Any, prob: Any, n_bins: int = 10, strategy: str = "quantile") -> dict:
    """Per-bin mean predicted probability, observed rate and count.

    `strategy` is "quantile" (bins of roughly equal count; tied probabilities
    share a bin, so there can be fewer than `n_bins`) or "uniform" (equal
    widths over [0, 1]). Empty bins are omitted. Returns {"table": DataFrame,
    "observed_over_expected": events / sum of probabilities (NaN if that sum
    is 0)}.
    """
    labels = _binary(y)
    probs = np.asarray(prob, dtype=float)
    if probs.shape != labels.shape:
        raise ValueError("y and prob have different lengths")
    if not ((probs >= 0) & (probs <= 1)).all():
        raise ValueError("prob must lie in [0, 1] with no missing values")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    if strategy == "quantile":
        edges = np.unique(np.quantile(probs, np.linspace(0, 1, n_bins + 1)))
    elif strategy == "uniform":
        edges = np.linspace(0, 1, n_bins + 1)
    else:
        raise ValueError("strategy must be 'quantile' or 'uniform'")
    bins = np.searchsorted(edges[1:-1], probs, side="left")
    table = (
        pd.DataFrame({"bin": bins, "prob": probs, "y": labels})
        .groupby("bin")
        .agg(mean_predicted=("prob", "mean"), observed_rate=("y", "mean"), count=("y", "size"))
        .reset_index(drop=True)
    )
    expected = float(probs.sum())
    return {
        "table": table,
        "observed_over_expected": float(labels.sum()) / expected if expected else float("nan"),
    }


def concentration_check(
    df: pd.DataFrame,
    value_col: str,
    entity_col: str,
    metric_fn: Metric,
    drop_top: Sequence[int] = (1, 10),
) -> pd.DataFrame:
    """Recompute the metric with the largest entities removed.

    Entities are ranked by the absolute value of their summed `value_col`. The
    first row is the full data (dropped = 0), then one row per entry of
    `drop_top`, with the metric, its change from the full value and the share
    of total absolute entity value removed. The metric is NaN when no rows are
    left.
    """
    totals = df.groupby(entity_col, sort=False)[value_col].sum().abs()
    ranked = totals.sort_values(ascending=False, kind="stable")
    grand_total = float(ranked.sum())
    full = float(metric_fn(df))
    rows = [{"dropped": 0, "n_entities_removed": 0, "value_share_removed": 0.0, "metric": full}]
    for k in drop_top:
        top = ranked.index[:k]
        kept = df[~df[entity_col].isin(top)]
        rows.append(
            {
                "dropped": int(k),
                "n_entities_removed": len(top),
                "value_share_removed": (
                    float(ranked.iloc[:k].sum()) / grand_total if grand_total else float("nan")
                ),
                "metric": float(metric_fn(kept)) if len(kept) else float("nan"),
            }
        )
    out = pd.DataFrame(rows)
    out["change"] = out["metric"] - full
    return out


def first_alert_dedup(
    df: pd.DataFrame, entity_col: str, period_col: str, flag_col: str
) -> pd.DataFrame:
    """Keep each entity's earliest flagged row, for counting entities once.

    The flag is boolean or 0/1; missing counts as not flagged. Entities never
    flagged are absent. If an entity has several flagged rows in its first
    flagged period, the first in input order is kept. Returned rows keep their
    index and input order. A flagged row with a missing entity or period
    raises.
    """
    flag = df[flag_col]
    if not flag.dropna().isin([0, 1]).all():
        raise ValueError(f"{flag_col!r} must be boolean or 0/1")
    positions = np.flatnonzero((flag == 1).fillna(False).to_numpy(dtype=bool))
    keys = df[[entity_col, period_col]].iloc[positions]
    if keys.isna().any().any():
        raise ValueError("flagged rows have a missing entity or period")
    keys = keys.set_axis(["entity", "period"], axis=1)
    keys.index = positions
    first = keys.sort_values("period", kind="stable").drop_duplicates("entity")
    return df.iloc[np.sort(first.index.to_numpy())]
