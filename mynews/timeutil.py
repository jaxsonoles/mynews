"""UTC in the database, local at the edges.

Every stored timestamp is `YYYY-MM-DDTHH:MM:SSZ`. The fixed width matters: it makes
string order equal time order, which the Recent stream's keyset pagination relies on.
"""
from datetime import UTC, datetime

FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def now() -> datetime:
    return datetime.now(UTC).replace(microsecond=0)


def iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    # Not strftime: on Linux %Y does not zero-pad years below 1000, which would
    # break the fixed width.
    return dt.astimezone(UTC).replace(microsecond=0, tzinfo=None).isoformat() + "Z"


def parse(s: str) -> datetime:
    if len(s) != 20 or s[-1] != "Z":
        raise ValueError(f"not a stored timestamp: {s!r}")
    return datetime.fromisoformat(s[:-1]).replace(tzinfo=UTC)


def day_start(dt: datetime) -> str:
    """Midnight UTC of dt's day, as a stored timestamp: where the daily budgets reset."""
    return iso(dt)[:10] + "T00:00:00Z"
