"""Polling schedule: backoff as a function of consecutive failures."""
from datetime import timedelta

from hypothesis import given
from hypothesis import strategies as st

from mynews import tuning
from mynews.fetch import next_due

from .conftest import NOW

every = st.integers(1, 3 * 24 * 60)
fails = st.integers(0, 1000)


@given(every)
def test_success_waits_exactly_the_interval(e):
    assert next_due(NOW, e, 0) == NOW + timedelta(minutes=e)


@given(every, fails)
def test_wait_is_at_least_the_interval_and_at_most_the_cap(e, f):
    wait = next_due(NOW, e, f) - NOW
    assert timedelta(minutes=e) <= wait <= timedelta(minutes=max(e, tuning.BACKOFF_CAP_MINUTES))


@given(every, fails)
def test_another_failure_never_shortens_the_wait(e, f):
    assert next_due(NOW, e, f + 1) >= next_due(NOW, e, f)


@given(every, st.integers(0, 6))
def test_wait_doubles_per_failure_until_the_cap(e, f):
    expected = min(e * 2 ** f, max(e, tuning.BACKOFF_CAP_MINUTES))
    assert next_due(NOW, e, f) - NOW == timedelta(minutes=expected)
