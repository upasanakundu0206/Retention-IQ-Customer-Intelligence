import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from backtest import CUTOFFS, HORIZON, features  # noqa: E402

CUT = pd.Timestamp("2011-06-12")


def rows(*items):
    return pd.DataFrame(
        [(i, 1, pd.Timestamp(d), r, r < 0) for i, d, r in items],
        columns=["Invoice", "CustomerID", "InvoiceDate", "Revenue", "IsCancel"])


def test_future_rows_and_late_cancellations_change_nothing():
    past = rows(("1", "2011-05-01", 100.0))
    future = rows(("C2", "2011-06-20", -100.0),  # late cancellation
                  ("3", "2011-06-12", 999.0))    # sale exactly at the cutoff
    with_future = pd.concat([past, future], ignore_index=True)
    pd.testing.assert_frame_equal(features(past, CUT), features(with_future, CUT))


def test_cancellation_before_cutoff_is_used():
    tx = rows(("1", "2011-05-01", 100.0), ("C2", "2011-05-05", -40.0))
    assert features(tx, CUT).loc[1, "spend_90"] == 60.0


def test_outcome_windows_do_not_overlap():
    for earlier, later in zip(CUTOFFS[:-1], CUTOFFS[1:]):
        assert earlier + HORIZON <= later