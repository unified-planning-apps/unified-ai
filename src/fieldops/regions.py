"""Region registry built from config/regions_metadata.json.

Madagascar has 23 administrative regions. The existing metadata and the
trained models cover 22 of them (Betsiboka is missing). Betsiboka is added
here so that it appears in every screen, flagged as not covered by the models.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METADATA_PATH = PROJECT_ROOT / "config" / "regions_metadata.json"

_EXTRA_REGIONS = [
    {
        "id": "MDG-BET",
        "name": "Betsiboka",
        "latitude": -16.9333,
        "longitude": 46.8333,
        "population_2023": None,
        "capital": "Maevatanana",
    }
]

_cache: list[dict[str, Any]] | None = None


def load_regions() -> list[dict[str, Any]]:
    global _cache
    if _cache is not None:
        return _cache
    with METADATA_PATH.open(encoding="utf-8") as handle:
        meta = json.load(handle)
    regions = [dict(item) for item in meta["regions"]]
    known = {r["id"] for r in regions}
    for extra in _EXTRA_REGIONS:
        if extra["id"] not in known and not any(
            r.get("name", "").lower() == extra["name"].lower() for r in regions
        ):
            regions.append(dict(extra))
    _cache = regions
    return regions


def region_index() -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in load_regions()}


def region_name(region_id: str) -> str:
    return region_index().get(region_id, {}).get("name", region_id)


def region_aliases() -> dict[str, str]:
    """Map every accepted spelling of a region code to the canonical id."""
    aliases: dict[str, str] = {}
    for rid in region_index():
        up = rid.upper()
        aliases[up] = rid
        aliases[up.replace("_", "-")] = rid
        aliases[up.replace("-", "_")] = rid
        suffix = up.replace("_", "-").split("-", 1)[-1]
        aliases.setdefault(suffix, rid)
    return aliases


def short_code(region_id: str) -> str:
    return region_id.upper().replace("_", "-").split("-", 1)[-1]
