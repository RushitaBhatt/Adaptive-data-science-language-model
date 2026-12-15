import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Headless plotting for report generation, and make `import adslm` work from anywhere.
os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SAMPLE_DIR = ROOT / "sample_data"


@pytest.fixture
def root():
    return ROOT


@pytest.fixture
def iris():
    return pd.read_csv(SAMPLE_DIR / "iris.csv")


@pytest.fixture
def housing():
    return pd.read_csv(SAMPLE_DIR / "housing_synth.csv")


@pytest.fixture
def clusters():
    return pd.read_csv(SAMPLE_DIR / "clusters.csv")


@pytest.fixture
def mixed_df():
    """A small frame with one column of each feature type plus a float target."""
    rng = np.random.default_rng(0)
    n = 200
    x = rng.normal(size=n)
    return pd.DataFrame({
        "num": x,
        "num_copy": x * 2 + 0.001 * rng.normal(size=n),  # almost perfectly correlated with num
        "code": rng.integers(0, 3, size=n),               # low-cardinality integer -> ordinal
        "cat": rng.choice(["a", "b", "c"], size=n),
        "when": pd.date_range("2024-01-01", periods=n).strftime("%Y-%m-%d"),
        "y": x * 3 + rng.normal(size=n),
    })
