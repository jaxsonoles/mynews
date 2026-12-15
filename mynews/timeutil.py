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
    return datetime.strptime(s, FORMAT).replace(tzinfo=UTC)
