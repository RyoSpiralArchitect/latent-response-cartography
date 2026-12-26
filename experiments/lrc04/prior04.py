"""Read the old exclusion set without torch. Run this module to rebuild it in the measurement environment."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layout04 as l
from layout04 import require

FILE = l.HERE / "legacy.txt"
PIN = "33ff720304d90159a42c80ab4e3c1dbb5a332a2b4f74053b3ec37b8b765f71b9"


def inventory():
    require(l.base.digest(FILE) == PIN, "legacy vocabulary")
    ids = set(map(int, FILE.read_text().split()))
    require(len(ids) == 10670, "legacy exclusions")
    return ids


def earlier():
    """Add the same integer fields as layout04, including non-vocabulary fields."""
    old = inventory()
    for name in (
        "lrc02/panel",
        "lrc02x/frames",
        "lrc03/frames",
        "lrc03b/frames",
        "lrc03c/frames",
    ):
        queue = [json.loads((l.HERE.parent / (name + ".json")).read_bytes())]
        while queue:
            item = queue.pop()
            if isinstance(item, dict):
                queue.extend(item.values())
            elif isinstance(item, list):
                queue.extend(item)
            elif isinstance(item, int):
                old.add(item)
    require(len(old) == 24815, "earlier integer fields")
    return old


if __name__ == "__main__":
    require(
        l.base.exclusions() == inventory() and l.old_ids() == earlier(),
        "environment drift",
    )
    print("Both sets reproduced from archive and seeded draws")
