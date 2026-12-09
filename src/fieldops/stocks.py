"""Humanitarian stock levels and coverage estimates."""
from __future__ import annotations

from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from .config import (
    RUSF_SACHETS_PER_CHILD_PER_DAY,
    RUTF_SACHETS_PER_CHILD_PER_DAY,
    STOCK_ITEMS,
    UNDER5_SHARE,
)
from .regions import region_index

ASSUMPTIONS = {
    "under5_share": UNDER5_SHARE,
    "rutf_sachets_per_child_per_day": RUTF_SACHETS_PER_CHILD_PER_DAY,
    "rusf_sachets_per_child_per_day": RUSF_SACHETS_PER_CHILD_PER_DAY,
    "basis": "Estimate based on predicted prevalence (SAM for RUTF, MAM for RUSF), not on admissions.",
}


def coverage_status(days: float | None) -> str:
    if days is None:
        return "unknown"
    if days < 14:
        return "critical"
    if days < 30:
        return "low"
    return "adequate"


def _expected_children(region_id: str, nutrition_snapshot: dict[str, Any] | None) -> tuple[float | None, float | None]:
    population = region_index().get(region_id, {}).get("population_2023")
    if not population or not nutrition_snapshot:
        return None, None
    payload = nutrition_snapshot.get("payload") or {}
    gam = payload.get("gam_pct")
    sam = payload.get("sam_pct")
    if gam is None or sam is None:
        return None, None
    under5 = population * UNDER5_SHARE
    sam_children = under5 * float(sam) / 100.0
    mam_children = under5 * max(float(gam) - float(sam), 0.0) / 100.0
    return sam_children, mam_children


async def region_stock(db: AsyncSession, region_id: str, nutrition_snapshot: dict[str, Any] | None) -> dict[str, Any]:
    rows = (
        await db.execute(
            text("SELECT item_code, quantity, updated_at, updated_by FROM fo_stock_levels WHERE region_id = :r"),
            {"r": region_id},
        )
    ).all()
    levels = {row.item_code: row for row in rows}
    items = []
    for item in STOCK_ITEMS:
        row = levels.get(item["code"])
        items.append(
            {
                **item,
                "quantity": float(row.quantity) if row else 0.0,
                "updated_at": row.updated_at.isoformat() if row else None,
                "updated_by": row.updated_by if row else None,
            }
        )
    qty = {i["code"]: i["quantity"] for i in items}
    sam_children, mam_children = _expected_children(region_id, nutrition_snapshot)
    rutf_days = rusf_days = None
    if sam_children and sam_children > 0:
        rutf_days = (qty["RUTF"] + qty["PLUMPY_NUT"]) / (sam_children * RUTF_SACHETS_PER_CHILD_PER_DAY)
    if mam_children and mam_children > 0:
        rusf_days = qty["RUSF"] / (mam_children * RUSF_SACHETS_PER_CHILD_PER_DAY)
    recorded = bool(rows)
    return {
        "region_id": region_id,
        "recorded": recorded,
        "items": items,
        "sam_coverage_days": round(rutf_days, 1) if rutf_days is not None else None,
        "mam_coverage_days": round(rusf_days, 1) if rusf_days is not None else None,
        "sam_status": coverage_status(rutf_days) if recorded else "no_data",
        "mam_status": coverage_status(rusf_days) if recorded else "no_data",
        "expected_sam_children": round(sam_children) if sam_children else None,
        "expected_mam_children": round(mam_children) if mam_children else None,
    }


async def save_stock(db: AsyncSession, region_id: str, quantities: dict[str, float], user: str) -> None:
    valid = {item["code"] for item in STOCK_ITEMS}
    for code, qty in quantities.items():
        if code not in valid:
            raise ValueError(f"Unknown stock item '{code}'")
        if qty < 0:
            raise ValueError("Quantities cannot be negative")
        await db.execute(
            text(
                """INSERT INTO fo_stock_levels (region_id, item_code, quantity, updated_by)
                   VALUES (:r, :c, :q, :u)
                   ON CONFLICT (region_id, item_code)
                   DO UPDATE SET quantity = EXCLUDED.quantity, updated_by = EXCLUDED.updated_by, updated_at = NOW()"""
            ),
            {"r": region_id, "c": code, "q": qty, "u": user},
        )
    await db.commit()
