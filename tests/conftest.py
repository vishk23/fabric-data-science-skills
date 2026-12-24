"""Shared synthetic panel: 300 entities x 18 months, label horizon 3."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills" / "datascience-cli" / "scripts"))

N_ENTITIES, N_PERIODS, HORIZON = 300, 18, 3
FIRST_PERIOD = 2020 * 12 + 1


def make_panel(seed: int = 0) -> pd.DataFrame:
    """Panel with two honest features, one noise feature and one leaked label.

    Events are simulated HORIZON months past the panel end, so every row's
    label window has closed at FIRST_PERIOD + N_PERIODS - 1 + HORIZON.
    """
    rng = np.random.default_rng(seed)
    risk = rng.normal(size=N_ENTITIES)
    hazard = 1 / (1 + np.exp(-(-3.6 + 0.8 * risk)))
    events = rng.random((N_ENTITIES, N_PERIODS + HORIZON)) < hazard[:, None]
    frames = []
    for t in range(N_PERIODS):
        y = events[:, t + 1 : t + 1 + HORIZON].any(axis=1).astype(int)
        frames.append(
            pd.DataFrame(
                {
                    "entity_id": np.arange(N_ENTITIES),
                    "period": FIRST_PERIOD + t,
                    "signal": risk + rng.normal(scale=1.0, size=N_ENTITIES),
                    "activity": 0.3 * risk + rng.normal(size=N_ENTITIES),
                    "noise": rng.normal(size=N_ENTITIES),
                    "leaky": y + rng.normal(scale=0.05, size=N_ENTITIES),
                    "value": rng.lognormal(mean=3, sigma=1, size=N_ENTITIES),
                    "y": y,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="session")
def _panel() -> pd.DataFrame:
    return make_panel()


@pytest.fixture
def panel(_panel: pd.DataFrame) -> pd.DataFrame:
    return _panel.copy()
