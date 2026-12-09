"""Demonstration data: weekly malaria test positivity for every region, labelled DEMO_SYNTHETIC.

Why: until the weekly DHIS2 data arrive, the database holds no weekly observations, so every region is
computed from the same default inputs and the map looks uniform. This script writes simulated weekly
observations so that the map, the alerts and the dashboard show what the platform does with varied data.

These figures are SIMULATED. They are written with source = 'DEMO_SYNTHETIC', the map shows a
"demonstration data" notice while they exist, and they are removed with --purge.
Each region gets its own deterministic positivity for the current week (stable between runs), spread over the four
risk classes and ordered mostly by the regional baseline; earlier weeks follow the season used to train the model.

Usage (from the backend project root):
    python scripts/seed_demo_data.py            # last 10 weeks
    python scripts/seed_demo_data.py --weeks 12
    python scripts/seed_demo_data.py --purge    # remove all demonstration observations
"""
from __future__ import annotations

import argparse
import asyncio
import math
import os
import random
import sys
import zlib
from datetime import date, timedelta
from pathlib import Path

from sqlalchemy import text

# Put the project root first on the import path, so that `src` is this project's package whatever the environment
# (an unset PYTHONPATH, or another package called `src` installed elsewhere), and run from the root so that .env is found.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

SOURCE = "DEMO_SYNTHETIC"
INCIDENCE_SCALE = 0.4  # same value as the recalibrated training script
TDR_DIVISOR = 10.0

# Annual incidence per 1000 inhabitants used by the training script (before scaling), by region id.
INCIDENCE_MOY = {
    "MDG-ANA": 120, "MDG-VAK": 180, "MDG-ITM": 200, "MDG-BMT": 250, "MDG-MAT": 160, "MDG-ATI": 190, "MDG-VAT": 350,
    "MDG-FIT": 380, "MDG-ANO": 420, "MDG-ATS": 400, "MDG-ANA2": 450, "MDG-ALA": 300, "MDG-BOE": 480, "MDG-SOF": 500,
    "MDG-MEN": 280, "MDG-MEN2": 320, "MDG-DIA": 380, "MDG-SAV": 420, "MDG-IHO": 150, "MDG-ASO": 340, "MDG_AND": 220,
    "MDG-AAN": 260,
}


def seasonal_factor(week: int) -> float:
    """Peak in mid-February (week 8), trough in late August (week 34): rainy season drives transmission."""
    base = 1.0 + 0.65 * math.cos(2 * math.pi * (week - 8) / 52)
    if week <= 4:
        base += 0.15
    return max(0.15, min(1.80, base))


def _unit(region_id: str, salt: str = "") -> float:
    return (zlib.crc32((salt + region_id).encode("utf-8")) % 1000) / 999.0


def target_positivity() -> dict[str, float]:
    """Positivity of the current week for every region in the demonstration scenario.

    Regions are ranked by their regional baseline incidence mixed with a stable random factor (so the
    coastal north-west and east tend to be higher than the highlands, with some surprises), then spread
    over the four classes: about 18 percent low, 34 percent moderate, 30 percent high, 18 percent critical.
    """
    ranked = sorted(INCIDENCE_MOY, key=lambda r: INCIDENCE_MOY[r] * (0.55 + 0.9 * _unit(r, "rank")))
    n = len(ranked)
    bands = [(0.18, 0.04, 0.09), (0.52, 0.12, 0.23), (0.82, 0.28, 0.47), (1.01, 0.53, 0.70)]
    out: dict[str, float] = {}
    for i, region_id in enumerate(ranked):
        q = i / (n - 1)
        lo_q = 0.0
        for hi_q, lo, hi in bands:
            if q < hi_q:
                out[region_id] = lo + (hi - lo) * ((q - lo_q) / (hi_q - lo_q))
                break
            lo_q = hi_q
    return out


def region_profile(region_id: str) -> tuple[float, float]:
    """(target positivity of the current week, test volume factor), stable for a given region."""
    return target_positivity()[region_id], _unit(region_id, "volume")


def level_of(positivity: float) -> str:
    return "VERT" if positivity < 0.10 else "JAUNE" if positivity < 0.25 else "ORANGE" if positivity < 0.50 else "ROUGE"


def simulate(region_id: str, weeks: int, today: date | None = None) -> list[dict]:
    """Weekly rows for one region. The latest week matches the region's target positivity; the earlier weeks
    follow the seasonal curve. The noise is seeded by the region, so the result is reproducible."""
    today = today or date.today()
    rng = random.Random(zlib.crc32(("noise" + region_id).encode("utf-8")))
    target, volume = region_profile(region_id)
    this_monday = today - timedelta(days=today.weekday())
    now_factor = seasonal_factor(today.isocalendar()[1])
    rows = []
    for k in range(weeks, 0, -1):
        monday = this_monday - timedelta(weeks=k)
        iso = monday.isocalendar()
        positivity = min(0.85, max(0.02, target * seasonal_factor(iso[1]) / now_factor * (1 + rng.uniform(-0.08, 0.08))))
        tests = int(120 + 380 * volume)
        cases = round(positivity * tests)
        rows.append({"region": region_id, "week": iso[1], "year": iso[0], "monday": monday, "cases": cases, "tests": tests,
                     "positivity": cases / tests})
    return rows


async def seed(weeks: int) -> list[dict]:
    from src.database import AsyncSessionLocal
    from src.fieldops.regions import load_regions

    known = {r["id"] for r in load_regions()}
    written: list[dict] = []
    async with AsyncSessionLocal() as db:
        for region_id in INCIDENCE_MOY:
            if region_id not in known:
                continue
            for row in simulate(region_id, weeks):
                await db.execute(
                    text(
                        """INSERT INTO malaria_observations
                           (region_code, semaine_iso, annee, date_debut_semaine, cas_confirmes, tests_realises, deces, source, valide)
                           VALUES (:r, :w, :y, :d, :c, :t, 0, :s, TRUE)
                           ON CONFLICT (region_code, semaine_iso, annee, source, date_debut_semaine)
                           DO UPDATE SET cas_confirmes = EXCLUDED.cas_confirmes, tests_realises = EXCLUDED.tests_realises"""
                    ),
                    {"r": row["region"], "w": row["week"], "y": row["year"], "d": row["monday"], "c": row["cases"], "t": row["tests"], "s": SOURCE},
                )
                written.append(row)
        await db.commit()
    return written


async def purge() -> int:
    from src.database import AsyncSessionLocal

    async with AsyncSessionLocal() as db:
        result = await db.execute(text("DELETE FROM malaria_observations WHERE source = :s"), {"s": SOURCE})
        await db.commit()
        return result.rowcount or 0


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weeks", type=int, default=10)
    parser.add_argument("--purge", action="store_true", help="remove all demonstration observations")
    args = parser.parse_args()
    if args.purge:
        print(f"{await purge()} demonstration observations removed.")
        return
    rows = await seed(max(4, min(args.weeks, 30)))
    latest: dict[str, dict] = {}
    for row in rows:
        latest[row["region"]] = row
    print(f"{len(rows)} simulated weekly observations written (source {SOURCE}).")
    print("Latest simulated positivity by region (the model turns this into a risk level):")
    for region_id, row in sorted(latest.items(), key=lambda kv: -kv[1]["positivity"]):
        print(f"  {region_id:9s} {row['positivity'] * 100:5.1f}%  {level_of(row['positivity'])}")
    print("Now run the predictions from the Dashboard. Remove these data with: python scripts/seed_demo_data.py --purge")


if __name__ == "__main__":
    asyncio.run(main())
