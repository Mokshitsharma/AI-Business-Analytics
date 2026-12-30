import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Before the app is imported: its own folder and no network
folder = Path(tempfile.mkdtemp())
os.environ.update(
    ENVIRONMENT="development", GOOGLE_API_KEY="", JOBS_DB=str(folder / "jobs.db"),
    UPLOADS_DIR=str(folder / "uploads"), OUTPUTS_DIR=str(folder / "outputs"),
)
sys.path.insert(0, str(Path(__file__).parents[1]))


@pytest.fixture
def shop() -> pd.DataFrame:
    """Orders where the channel and the visits decide the result, and `noise` does not."""
    rng = np.random.default_rng(0)
    n = 400
    channel, visits = rng.choice(["web", "store"], n), rng.integers(0, 30, n)
    return pd.DataFrame({
        "order_no": np.arange(n) + 1000,
        "date": (pd.Timestamp("2025-01-01") + pd.to_timedelta(np.arange(n), unit="D")).strftime("%Y-%m-%d"),
        "channel": channel, "visits": visits, "noise": rng.normal(size=n),
        "bought": np.where(rng.random(n) < 0.1 + 0.4 * (channel == "web") + 0.015 * visits, "yes", "no"),
        "amount": 100 + 80 * (channel == "web") + 6 * visits + rng.normal(0, 10, n),
    })
