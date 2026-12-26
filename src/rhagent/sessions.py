"""Core US equity sessions, including holidays, DST and early closes."""

from datetime import date, datetime
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import pandas as pd


def valid_sessions(index: pd.DatetimeIndex, *, consecutive: bool = False) -> bool:
    """A daily series must consist of exchange sessions, never calendar padding."""
    if index.empty or index.tz is not None or index.hasnans:
        return False
    loc = xcals.get_calendar("XNYS").sessions.get_indexer(index)
    return bool((loc >= 0).all() and (not consecutive or (loc[1:] == loc[:-1] + 1).all()))


def latest_completed_session(now: datetime) -> date:
    """Last NYSE session whose regular close has occurred at this instant."""
    if now.utcoffset() is None:
        raise ValueError("session checks need a timezone-aware clock")
    calendar = xcals.get_calendar("XNYS")
    day = now.astimezone(ZoneInfo("America/New_York")).date()
    if not calendar.first_session.date() <= day <= calendar.last_session.date():
        raise ValueError("date outside the available NYSE calendar")
    closes = calendar.schedule["close"]
    index = closes.searchsorted(pd.Timestamp(now), side="right") - 1
    if index < 0:
        raise ValueError("no completed NYSE session available")
    return closes.index[index].date()


def in_next_regular_session(now: datetime, decision_day: date) -> bool:
    """Whether now is inside the first regular session after decision_day."""
    if now.utcoffset() is None:
        raise ValueError("session checks need a timezone-aware clock")
    calendar = xcals.get_calendar("XNYS")
    schedule = calendar.schedule
    position = schedule.index.searchsorted(pd.Timestamp(decision_day), side="right")
    if position >= len(schedule):
        raise ValueError("no NYSE session after the decision date")
    bounds = schedule.iloc[position]
    moment = pd.Timestamp(now).tz_convert("UTC")
    return bool(pd.Timestamp(bounds["open"]).tz_convert("UTC") <= moment
                < pd.Timestamp(bounds["close"]).tz_convert("UTC"))
