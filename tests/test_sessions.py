from datetime import date, datetime

import pytest

from rhagent.sessions import latest_completed_session


@pytest.mark.parametrize("now,expected", [
    ("2026-12-11T20:59:59+00:00", "2026-12-10"),
    ("2026-12-11T21:00:00+00:00", "2026-12-11"),
    ("2026-12-12T22:00:00+00:00", "2026-12-11"),
    ("2026-11-26T17:00:00-05:00", "2026-11-25"),
    ("2026-11-27T12:59:59-05:00", "2026-11-25"),
    ("2026-11-27T13:00:00-05:00", "2026-11-27"),
    ("2026-12-24T13:01:00-05:00", "2026-12-24"),
    ("2026-07-03T21:00:00+00:00", "2026-07-02"),
    ("2026-07-06T20:00:00+00:00", "2026-07-06"),
    ("2027-03-02T11:17:00+00:00", "2027-03-01"),
])
def test_latest_completed_session(now, expected):
    assert latest_completed_session(datetime.fromisoformat(now)) == date.fromisoformat(expected)


def test_no_implicit_clock_or_extrapolation():
    with pytest.raises(ValueError):
        latest_completed_session(datetime(2026, 12, 12))
    with pytest.raises(ValueError):
        latest_completed_session(datetime.fromisoformat("2100-01-01T20:00:00+00:00"))
