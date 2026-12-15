"""Stored timestamps: fixed width, so string order is time order."""
from datetime import UTC, datetime, timedelta, timezone

from hypothesis import given
from hypothesis import strategies as st

from mynews.timeutil import iso, parse

moments = st.datetimes(min_value=datetime(1, 1, 2), max_value=datetime(9999, 12, 30),
                       timezones=st.sampled_from([UTC, timezone(timedelta(hours=-7)),
                                                  timezone(timedelta(hours=5, minutes=30))]))


@given(moments)
def test_round_trip_to_the_second(dt):
    assert parse(iso(dt)) == dt.astimezone(UTC).replace(microsecond=0)


@given(moments)
def test_width_is_fixed(dt):
    s = iso(dt)
    assert len(s) == 20 and s.endswith("Z") and s[10] == "T"


@given(moments, moments)
def test_string_order_is_time_order(a, b):
    ta, tb = a.replace(microsecond=0), b.replace(microsecond=0)
    assert (iso(a) < iso(b)) == (ta < tb)
    assert (iso(a) == iso(b)) == (ta == tb)


def test_naive_datetimes_are_read_as_utc():
    assert iso(datetime(2026, 12, 15, 6, 0, 0)) == "2026-12-15T06:00:00Z"
