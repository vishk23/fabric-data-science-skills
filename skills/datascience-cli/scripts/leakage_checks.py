"""Leakage checks for entity-by-period panels.

Every check returns a dict with a boolean `ok`, the check's name under `check`,
and the figures behind the verdict. Nothing is printed. A passing result covers
only what that check tests; it is not proof that a model is free of leakage.

Periods are whole numbers in the same units as `horizon` (for months, for
example year * 12 + month).

Self-contained: needs numpy, pandas and scikit-learn, and can be pasted into a
notebook cell.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def _periods(periods: Any, name: str = "periods") -> np.ndarray:
    arr = np.asarray(periods)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if arr.dtype.kind in "iu":
        return arr.astype(np.int64)
    if arr.dtype.kind == "f" and np.isfinite(arr).all() and (arr == np.round(arr)).all():
        return arr.astype(np.int64)
    raise TypeError(f"{name} must be whole numbers, for example year * 12 + month")


def _binary(y: Any) -> np.ndarray:
    arr = np.asarray(y)
    if arr.ndim != 1 or pd.isna(arr).any() or not np.isin(arr, [0, 1]).all():
        raise ValueError("y must be one-dimensional and contain only 0 and 1")
    return arr.astype(int)


def check_forward_only(train_periods: Any, test_periods: Any, horizon: int) -> dict:
    """ok iff max(train) + horizon <= min(test), and max(train) < min(test)."""
    if horizon < 0:
        raise ValueError("horizon must be >= 0")
    last_train = int(_periods(train_periods, "train_periods").max())
    first_test = int(_periods(test_periods, "test_periods").min())
    gap = first_test - last_train
    return {
        "check": "forward_only",
        "ok": bool(gap >= max(horizon, 1)),
        "max_train_period": last_train,
        "min_test_period": first_test,
        "gap": gap,
        "horizon": int(horizon),
    }


def check_entity_overlap(train_entities: Any, test_entities: Any) -> dict:
    """Count and share of distinct test entities that also appear in training.

    Informational: `ok` is always True.
    """
    train = set(pd.Series(train_entities).dropna())
    test = set(pd.Series(test_entities).dropna())
    if not test:
        raise ValueError("test_entities is empty")
    both = len(train & test)
    return {
        "check": "entity_overlap",
        "ok": True,
        "n_test_entities": len(test),
        "n_overlap": both,
        "share_of_test": both / len(test),
        "note": (
            "Overlap is normal in forward validation. Report this share: the scores "
            "describe mostly known entities when it is high."
        ),
    }


def single_feature_scan(X: Any, y: Any, threshold: float = 0.95) -> dict:
    """AUC of each numeric feature alone, as max(auc, 1 - auc).

    Features above `threshold` are listed in `flagged` as suspected label
    leaks. Missing values are dropped per feature. Constant, non-numeric and
    all-missing columns, and columns whose non-missing rows hold one class, are
    listed in `skipped` with the reason. ok iff at least one feature was
    scanned and none was flagged. A leak through the pattern of missing values
    or through a combination of features is not detected.
    """
    frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
    labels = _binary(y)
    if len(frame) != len(labels):
        raise ValueError("X and y have different lengths")
    if np.unique(labels).size < 2:
        raise ValueError("y needs both classes")

    aucs: dict = {}
    skipped: dict = {}
    for position, name in enumerate(frame.columns):
        column = frame.iloc[:, position]
        if not pd.api.types.is_numeric_dtype(column):
            skipped[name] = "not numeric"
            continue
        present = column.notna().to_numpy()
        values = column[present]
        if values.empty:
            skipped[name] = "all missing"
        elif values.nunique() < 2:
            skipped[name] = "constant"
        elif np.unique(labels[present]).size < 2:
            skipped[name] = "one class among non-missing rows"
        else:
            # Ranks preserve the AUC and also order infinite values.
            auc = float(roc_auc_score(labels[present], values.rank().to_numpy()))
            aucs[name] = max(auc, 1.0 - auc)

    flagged = [name for name, auc in aucs.items() if auc > threshold]
    return {
        "check": "single_feature_scan",
        "ok": bool(aucs) and not flagged,
        "threshold": threshold,
        "flagged": flagged,
        "auc": aucs,
        "n_scanned": len(aucs),
        "skipped": skipped,
    }


def check_label_windows_closed(periods: Any, horizon: int, as_of: int) -> dict:
    """ok iff every row satisfies period + horizon <= as_of."""
    if horizon < 0:
        raise ValueError("horizon must be >= 0")
    arr = _periods(periods)
    n_open = int((arr + horizon > as_of).sum())
    return {
        "check": "label_windows_closed",
        "ok": n_open == 0,
        "n_rows": int(arr.size),
        "n_open": n_open,
        "max_period": int(arr.max()),
        "last_closed_period": int(as_of - horizon),
    }


def shuffled_label_baseline(
    fit_predict: Callable[[Any, np.ndarray, Any], Any],
    X: Any,
    y: Any,
    periods: Any,
    splitter: Any,
    n_iter: int = 5,
    seed: int = 0,
    tolerance: float = 0.05,
) -> dict:
    """Refit on labels shuffled within each period; mean validation AUC.

    `fit_predict(X_tr, y_tr, X_va)` returns one score per row of X_va. Both
    training and validation labels come from the shuffled vector. ok iff the
    mean AUC is within 0.5 +/- `tolerance`. Folds whose validation labels hold
    one class are not scored.

    A failure points at the evaluation harness, such as rows shared between
    training and validation. It cannot detect a feature derived from the true
    label, or leakage computed outside `fit_predict`: use single_feature_scan
    and check_forward_only for those.
    """
    labels = _binary(y)
    arr = _periods(periods)
    if not len(arr) == len(labels) == len(X):
        raise ValueError("X, y and periods have different lengths")
    if n_iter < 1:
        raise ValueError("n_iter must be >= 1")

    def take(data: Any, index: np.ndarray) -> Any:
        return data.iloc[index] if hasattr(data, "iloc") else np.asarray(data)[index]

    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(arr == p) for p in np.unique(arr)]
    folds = list(splitter.split(X, labels))
    aucs = []
    for _ in range(n_iter):
        shuffled = labels.copy()
        for index in groups:
            shuffled[index] = rng.permutation(labels[index])
        for train, valid in folds:
            if np.unique(shuffled[valid]).size < 2:
                continue
            scores = fit_predict(take(X, train), shuffled[train], take(X, valid))
            aucs.append(float(roc_auc_score(shuffled[valid], np.asarray(scores))))
    if not aucs:
        raise ValueError("no fold had both classes in validation")
    mean_auc = float(np.mean(aucs))
    return {
        "check": "shuffled_label_baseline",
        "ok": bool(abs(mean_auc - 0.5) <= tolerance),
        "mean_auc": mean_auc,
        "min_auc": min(aucs),
        "max_auc": max(aucs),
        "n_fits_scored": len(aucs),
        "tolerance": tolerance,
    }


def run_all(
    train_periods: Any,
    test_periods: Any,
    horizon: int,
    *,
    train_entities: Any = None,
    test_entities: Any = None,
    X: Any = None,
    y: Any = None,
    threshold: float = 0.95,
    periods: Any = None,
    as_of: Optional[int] = None,
    fit_predict: Optional[Callable] = None,
    splitter: Any = None,
    n_iter: int = 5,
    seed: int = 0,
    tolerance: float = 0.05,
) -> list[dict]:
    """Run every check whose inputs are given and return their results in order.

    The forward-only check always runs. A check with no inputs is absent from
    the list, so read the `check` names to see what ran. Giving only one of
    `train_entities`/`test_entities` or `fit_predict`/`splitter`, or `as_of`
    or `fit_predict` without what it needs, raises ValueError. `periods`, `X`
    and `y` are aligned rows of the panel.
    """
    if (train_entities is None) != (test_entities is None):
        raise ValueError("give both train_entities and test_entities, or neither")
    if (fit_predict is None) != (splitter is None):
        raise ValueError("give both fit_predict and splitter, or neither")
    if as_of is not None and periods is None:
        raise ValueError("as_of needs periods")
    if fit_predict is not None and (X is None or y is None or periods is None):
        raise ValueError("fit_predict needs X, y and periods")
    if (X is None) != (y is None):
        raise ValueError("give both X and y, or neither")

    results = [check_forward_only(train_periods, test_periods, horizon)]
    if train_entities is not None:
        results.append(check_entity_overlap(train_entities, test_entities))
    if X is not None:
        results.append(single_feature_scan(X, y, threshold))
    if as_of is not None:
        results.append(check_label_windows_closed(periods, horizon, as_of))
    if fit_predict is not None:
        results.append(
            shuffled_label_baseline(
                fit_predict, X, y, periods, splitter, n_iter=n_iter, seed=seed, tolerance=tolerance
            )
        )
    return results
