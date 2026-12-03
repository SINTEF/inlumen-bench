"""The frozen dev/test split of the ServiceCraft cases.

inLUMEN is tuned (prompts, rules, repair) only on the `dev` cases; the `test` cases are run only
for reported results. The split is fixed in `splits/servicecraft-v1.json` and never changes: a new
split gets a new file and name. See that file's `rule` for how it was drawn.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

NAME = "servicecraft-v1"
SPLITS = ("dev", "test")


@cache
def load(name: str = NAME) -> dict:
    return json.loads((Path(__file__).parent / "splits" / f"{name}.json").read_text())


def cases(split: str, name: str = NAME) -> list[str]:
    """The case numbers ("001", ...) of `split`."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; use one of {', '.join(SPLITS)}")
    return list(load(name)[split])


def of(case: str, name: str = NAME) -> str:
    """"dev" or "test" for a case ID or number; "" when the split doesn't list it."""
    number = str(case)[:3]
    return next((s for s in SPLITS if number in load(name)[s]), "")
