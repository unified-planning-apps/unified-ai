"""Create an SMS dispatch and send it to agents: shared by alert dispatches and recipe dispatches."""
from __future__ import annotations

from typing import Any, Sequence

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from .sms import send_sms


async def send_dispatch(
    db: AsyncSession,
    *,
    alert_id: int | None,
    region_id: str,
    kind: str,
    level: str | None,
    message: str,
    sent_by: str,
    agents: Sequence[Any],
    recipe_id: int | None = None,
) -> dict[str, Any]:
    """Record the dispatch, send the message to every agent and record each outcome.

    The caller commits. `agents` are rows with id, full_name and phone.
    """
    dispatch = (
        await db.execute(
            text(
                """INSERT INTO fo_dispatches (alert_id, region_id, kind, level, message, sent_by, recipe_id)
                   VALUES (:a, :r, :k, :l, :m, :u, :rc) RETURNING id, created_at"""
            ),
            {"a": alert_id, "r": region_id, "k": kind, "l": level, "m": message, "u": sent_by, "rc": recipe_id},
        )
    ).first()
    results: list[dict[str, Any]] = []
    for agent in agents:
        outcome = await send_sms(agent.phone, message)
        status_value = "queued" if outcome.get("ok") else "failed"
        await db.execute(
            text(
                """INSERT INTO fo_dispatch_recipients (dispatch_id, agent_id, phone, status, provider_message_id, error)
                   VALUES (:d, :a, :p, :s, :m, :e)"""
            ),
            {"d": dispatch.id, "a": agent.id, "p": agent.phone, "s": status_value, "m": outcome.get("message_id"), "e": outcome.get("error")},
        )
        results.append({"agent_id": agent.id, "agent_name": agent.full_name, "phone": agent.phone, "status": status_value, "error": outcome.get("error")})
    delivered = sum(1 for r in results if r["status"] == "queued")
    return {"dispatch_id": dispatch.id, "recipients": len(results), "delivered": delivered, "failed": len(results) - delivered, "results": results}
