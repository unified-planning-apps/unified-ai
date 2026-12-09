"""Field-agent accounts created by an administrator or a coordinator.

An agent account is always attached to ONE region, chosen at creation: the user account (users.region_id) and the agent profile
(fo_agents.region_id) are written together, in the same transaction, with the same region. The agent is then listed in that
region (Agents tab of the region) and receives the alerts of that region.
"""
from __future__ import annotations

from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from .phone import normalize_phone
from .regions import region_index


class AccountError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


async def create_agent_account(
    db: AsyncSession,
    *,
    full_name: str,
    phone: str,
    username: str,
    email: str,
    password: str,
    region_id: str,
    role: str = "community health worker",
    facility: str | None = None,
) -> dict[str, Any]:
    """Create the user account and the agent profile of a field agent, approved and active, in the given region.
    The caller commits (or rolls back)."""
    if not region_id or region_id not in region_index():
        raise AccountError(422, "UNKNOWN_REGION", "A valid region is required: the agent account is attached to it.")
    normalized = normalize_phone(phone)
    if normalized is None:
        raise AccountError(422, "INVALID_PHONE", "Invalid Madagascar mobile number.")
    taken = (await db.execute(text("SELECT 1 FROM users WHERE lower(username) = lower(:u) OR lower(email) = lower(:e)"), {"u": username, "e": email})).first()
    if taken:
        raise AccountError(409, "ACCOUNT_ALREADY_EXISTS", "This username or email is already registered.")
    existing = (await db.execute(text("SELECT id, user_id FROM fo_agents WHERE phone = :p"), {"p": normalized})).first()
    if existing is not None and existing.user_id is not None:
        raise AccountError(409, "PHONE_ALREADY_USED", "This phone number already has an account.")

    from .agent_portal import _hash  # same hashing as the public sign-up

    columns = {r[0] for r in (await db.execute(text("SELECT column_name FROM information_schema.columns WHERE table_name = 'users' AND table_schema = current_schema()"))).all()}
    cols = ["username", "email", "hashed_password", "role", "region_id", "is_active"]
    marks = [":username", ":email", ":hash", "'viewer'", ":region", "TRUE"]
    params: dict[str, Any] = {"username": username, "email": email, "hash": _hash(password), "region": region_id}
    if "full_name" in columns:
        cols.append("full_name"); marks.append(":full_name"); params["full_name"] = full_name.strip()
    if "organisation" in columns and facility:
        cols.append("organisation"); marks.append(":organisation"); params["organisation"] = facility
    for extra in ("created_at", "updated_at"):
        if extra in columns:
            cols.append(extra); marks.append("NOW()")
    user_id = (await db.execute(text(f"INSERT INTO users ({', '.join(cols)}) VALUES ({', '.join(marks)}) RETURNING id"), params)).scalar_one()
    if existing is not None:  # a contact created earlier by an administrator: it takes the account and the chosen region
        await db.execute(
            text("UPDATE fo_agents SET user_id = :u, region_id = :r, status = 'approved', active = TRUE, full_name = :n, email = COALESCE(email, :e), updated_at = NOW() WHERE id = :i"),
            {"u": user_id, "r": region_id, "n": full_name.strip(), "e": email, "i": existing.id},
        )
        agent_id = existing.id
    else:
        agent_id = (
            await db.execute(
                text(
                    """INSERT INTO fo_agents (full_name, phone, region_id, role, email, active, status, origin, user_id, facility)
                       VALUES (:n, :p, :r, :ro, :e, TRUE, 'approved', 'admin', :u, :f) RETURNING id"""
                ),
                {"n": full_name.strip(), "p": normalized, "r": region_id, "ro": role, "e": email, "u": user_id, "f": facility},
            )
        ).scalar_one()
    return {"agent_id": agent_id, "user_id": user_id, "username": username, "region_id": region_id, "phone": normalized}
