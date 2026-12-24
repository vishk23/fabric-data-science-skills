"""Forward-only validation splits for entity-by-period panels.

A panel has one row per entity per period. The label of a row in period s is
"event within the next H periods", so it is only known once period s + H has
been observed. A training row may therefore be used to validate period v only
if s + H <= v (and s < v).

Self-contained: needs numpy and pandas only, and can be pasted into a notebook
cell.
"""

from __future__ import annotations

import datetime as _dt
import re
from typing import Any, Iterator, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

_MONTH_STRING = re.compile(r"(\d{4})-(0[1-9]|1[0-2])")


def period_index(values: Any) -> np.ndarray:
    """Convert months to consecutive integers, year * 12 + month.

    Accepts 'YYYY-MM' strings, monthly pandas Periods, and Timestamps,
    datetimes or numpy datetime64 values (the day is ignored). Missing values,
    non-monthly Periods and any other type raise.
    """
    series = pd.Series(values)
    if series.isna().any():
        raise ValueError("period_index: values contain missing entries")
    out = np.empty(len(series), dtype=np.int64)
    for i, value in enumerate(series):
        if isinstance(value, str):
            match = _MONTH_STRING.fullmatch(value)
            if match is None:
                raise ValueError(f"period_index: not a 'YYYY-MM' string: {value!r}")
            year, month = int(match.group(1)), int(match.group(2))
        elif isinstance(value, pd.Period):
            if value.freqstr != "M":
                raise ValueError(f"period_index: Period must be monthly, got {value.freqstr!r}")
            year, month = value.year, value.month
        elif isinstance(value, (_dt.date, np.datetime64)):
            stamp = pd.Timestamp(value)
            year, month = stamp.year, stamp.month
        else:
            raise TypeError(f"period_index: unsupported value type {type(value).__name__}")
        out[i] = year * 12 + month
    return out


def _int_periods(periods: Any) -> np.ndarray:
    """Return a 1-D int64 array from integer-coded periods; raise otherwise."""
    arr = np.asarray(periods)
    if arr.ndim != 1:
        raise ValueError("periods must be one-dimensional")
    if arr.dtype.kind in "iu":
        return arr.astype(np.int64)
    if arr.dtype.kind == "f" and np.isfinite(arr).all() and (arr == np.round(arr)).all():
        return arr.astype(np.int64)
    raise TypeError("periods must be whole numbers; convert dates with period_index()")


def _check_horizon(horizon: int) -> int:
    if not isinstance(horizon, (int, np.integer)) or horizon < 0:
        raise ValueError("horizon must be an integer >= 0")
    return int(horizon)


def _train_mask(periods: np.ndarray, valid_period: int, horizon: int) -> np.ndarray:
    # max(horizon, 1): with horizon 0 the validation period itself stays out.
    return periods + max(horizon, 1) <= valid_period


def closed_window_mask(periods: Any, horizon: int, as_of: int) -> np.ndarray:
    """Boolean mask of rows whose label window has closed: period + horizon <= as_of.

    `periods` and `as_of` are integer-coded in the same units. `as_of` is the
    last period whose outcomes are completely observed.
    """
    return _int_periods(periods) + _check_horizon(horizon) <= int(as_of)


def forward_folds(periods: Any, n_valid: int, horizon: int) -> list[int]:
    """Last `n_valid` distinct periods that have at least one allowed training period.

    Returned in ascending order. Fewer than `n_valid` are returned when the
    panel is too short; ValueError when no period qualifies. It does not check
    that the validation labels have closed: filter with closed_window_mask()
    first.
    """
    if n_valid < 1:
        raise ValueError("n_valid must be >= 1")
    horizon = _check_horizon(horizon)
    distinct = np.unique(_int_periods(periods))
    eligible = [int(v) for v in distinct if _train_mask(distinct, v, horizon).any()]
    if not eligible:
        raise ValueError(f"no period has training data {horizon} or more periods before it")
    return eligible[-n_valid:]


class ForwardPeriodSplit:
    """scikit-learn compatible forward-only splitter with a label-horizon embargo.

    One fold per entry of `valid_periods`. The validation set is every row of
    that period; the training set is every row with period s such that
    s + horizon <= v and s < v. Indices are positions in `periods`, so X must
    have the same rows in the same order.

    split() raises ValueError when X has a different number of rows, when a
    fingerprint column is missing or differs (DataFrame X only; arrays get the
    row count check alone), when a validation period has no rows, or when a
    fold has fewer than `min_train_rows` training rows. `calls` counts split()
    invocations, so a caller can assert that a tool used this splitter.

    `shuffle` is False: FLAML reads this attribute and, when it is absent,
    permutes each fold's training positions before fitting.
    """

    shuffle = False

    def __init__(
        self,
        periods: Any,
        valid_periods: Sequence[int],
        horizon: int,
        fingerprint: Optional[Mapping[str, Any]] = None,
        min_train_rows: int = 1,
    ) -> None:
        self.periods = _int_periods(periods).copy()
        self.valid_periods = [int(v) for v in valid_periods]
        if not self.valid_periods:
            raise ValueError("valid_periods is empty")
        self.horizon = _check_horizon(horizon)
        self.min_train_rows = max(int(min_train_rows), 1)
        self.fingerprint: Optional[dict[str, np.ndarray]] = None
        if fingerprint is not None:
            self.fingerprint = {k: np.array(v, dtype=float) for k, v in fingerprint.items()}
            for name, expected in self.fingerprint.items():
                if expected.shape != self.periods.shape:
                    raise ValueError(f"fingerprint column {name!r} is not aligned with periods")
        self.calls = 0

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        """Number of folds."""
        return len(self.valid_periods)

    def split(
        self, X: Any, y: Any = None, groups: Any = None
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Validate X, then return an iterator of (train_positions, valid_positions)."""
        self.calls += 1
        self._check_rows(X)
        return iter(self._folds())

    def _check_rows(self, X: Any) -> None:
        n_rows = X.shape[0] if hasattr(X, "shape") else len(X)
        if n_rows != len(self.periods):
            raise ValueError(f"X has {n_rows} rows, expected {len(self.periods)}")
        if self.fingerprint is None or not isinstance(X, pd.DataFrame):
            return
        for name, expected in self.fingerprint.items():
            if name not in X.columns:
                raise ValueError(f"fingerprint column {name!r} is missing from X")
            actual = X[name].to_numpy(dtype=float, na_value=np.nan)
            # The tolerance admits a float32 round trip.
            if not np.allclose(actual, expected, rtol=1e-6, atol=1e-9, equal_nan=True):
                raise ValueError(f"fingerprint mismatch in {name!r}: rows were reordered or changed")

    def _folds(self) -> list[tuple[np.ndarray, np.ndarray]]:
        folds = []
        for v in self.valid_periods:
            valid = np.flatnonzero(self.periods == v)
            train = np.flatnonzero(_train_mask(self.periods, v, self.horizon))
            if valid.size == 0:
                raise ValueError(f"validation period {v} has no rows")
            if train.size < self.min_train_rows:
                raise ValueError(
                    f"validation period {v}: {train.size} training rows, "
                    f"need at least {self.min_train_rows}"
                )
            folds.append((train, valid))
        return folds


def describe_folds(splitter: ForwardPeriodSplit, y: Any = None) -> pd.DataFrame:
    """One row per fold: validation period, row counts, last training period.

    With binary `y` (aligned to the splitter's rows) also train_events and
    valid_events. Does not count towards `splitter.calls`.
    """
    labels = None if y is None else np.asarray(y)
    if labels is not None and len(labels) != len(splitter.periods):
        raise ValueError("y is not aligned with the splitter's periods")
    rows = []
    for v, (train, valid) in zip(splitter.valid_periods, splitter._folds()):
        row = {
            "valid_period": v,
            "train_rows": int(train.size),
            "valid_rows": int(valid.size),
            "last_train_period": int(splitter.periods[train].max()),
        }
        if labels is not None:
            row["train_events"] = int(labels[train].sum())
            row["valid_events"] = int(labels[valid].sum())
        rows.append(row)
    return pd.DataFrame(rows)
