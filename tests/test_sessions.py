from datetime import date, datetime

import pytest

from rhagent.sessions import in_next_regular_session, latest_completed_session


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


@pytest.mark.parametrize("now,decision_day,expected", [
    ("2026-12-09T16:01:00-05:00", "2026-12-09", False),
    ("2026-12-10T09:29:59-05:00", "2026-12-09", False),
    ("2026-12-10T09:30:00-05:00", "2026-12-09", True),
    ("2026-12-10T15:59:59-05:00", "2026-12-09", True),
    ("2026-12-10T16:00:00-05:00", "2026-12-09", False),
    ("2026-11-27T09:29:59-05:00", "2026-11-25", False),
    ("2026-11-27T09:30:00-05:00", "2026-11-25", True),
    ("2026-11-27T12:59:59-05:00", "2026-11-25", True),
    ("2026-11-27T13:00:00-05:00", "2026-11-25", False),
    ("2026-12-12T10:00:00-05:00", "2026-12-11", False),
    ("2026-12-13T10:00:00-05:00", "2026-12-11", False),
    ("2026-12-14T09:30:00-05:00", "2026-12-11", True),
    ("2026-07-02T09:29:59-04:00", "2026-07-01", False),
    ("2026-07-02T09:30:00-04:00", "2026-07-01", True),
    ("2026-07-02T16:00:00-04:00", "2026-07-01", False),
])
def test_in_next_regular_session(now, decision_day, expected):
    assert in_next_regular_session(datetime.fromisoformat(now), date.fromisoformat(decision_day)) is expected


def test_in_next_regular_session_rejects_a_naive_clock():
    with pytest.raises(ValueError):
        in_next_regular_session(datetime(2026, 12, 10, 9, 30), date(2026, 12, 9))
