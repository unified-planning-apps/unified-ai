"""Clean-up of the accounts before a demonstration: every account is removed except one administrator.

What happens to the people behind the removed accounts:
- an approved agent keeps existing as an SMS contact (he still receives the alerts of his region) but loses his sign-in;
- a sign-up request that was never approved, or that was rejected, is deleted with its account.
Nothing else is touched: predictions, alerts, reports and the history of the SMS are kept.
"""
from __future__ import annotations

from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession


async def plan_reset(db: AsyncSession, keep_username: str) -> dict[str, Any]:
    """What a reset would do, without doing it."""
    keep = (await db.execute(text("SELECT id, username, role FROM users WHERE lower(username) = lower(:u)"), {"u": keep_username})).first()
    if keep is None:
        raise ValueError(f"The account '{keep_username}' does not exist: nothing can be kept, so nothing is deleted.")
    others = (await db.execute(text("SELECT id, username, role, region_id FROM users WHERE id <> :k ORDER BY id"), {"k": keep.id})).all()
    ids = [u.id for u in others]
    linked = []
    if ids:
        linked = (await db.execute(text("SELECT id, full_name, region_id, status FROM fo_agents WHERE user_id = ANY(:ids) ORDER BY id"), {"ids": ids})).all()
    return {
        "keep": {"id": keep.id, "username": keep.username, "role": keep.role},
        "delete": [dict(u._mapping) for u in others],
        "agents_kept_as_contacts": [dict(a._mapping) for a in linked if a.status == "approved"],
        "requests_deleted": [dict(a._mapping) for a in linked if a.status != "approved"],
    }


async def reset_accounts(db: AsyncSession, keep_username: str) -> dict[str, int]:
    """Delete every account except `keep_username`. The caller commits."""
    plan = await plan_reset(db, keep_username)
    ids = [u["id"] for u in plan["delete"]]
    if not ids:
        return {"accounts_deleted": 0, "agents_unlinked": 0, "requests_deleted": 0}
    req_ids = [a["id"] for a in plan["requests_deleted"]]
    if req_ids:
        await db.execute(text("DELETE FROM fo_agents WHERE id = ANY(:r)"), {"r": req_ids})
    unlinked = await db.execute(text("UPDATE fo_agents SET user_id = NULL, updated_at = NOW() WHERE user_id = ANY(:ids)"), {"ids": ids})
    await db.execute(text("DELETE FROM users WHERE id = ANY(:ids)"), {"ids": ids})
    return {"accounts_deleted": len(ids), "agents_unlinked": unlinked.rowcount, "requests_deleted": len(req_ids)}


async def deactivate_other_agents(db: AsyncSession, keep_agent_id: int | None) -> int:
    """Stop the SMS to every agent contact except one (they stay in the database, only marked inactive). The caller commits."""
    result = await db.execute(text("UPDATE fo_agents SET active = FALSE, updated_at = NOW() WHERE active AND (CAST(:k AS INTEGER) IS NULL OR id <> CAST(:k AS INTEGER))"), {"k": keep_agent_id})
    return result.rowcount
