"""Agent management endpoints."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from .agent_accounts import AccountError, create_agent_account
from .auth import WRITE_ROLES, current_user, deny_agent, require_admin, require_writer
from .db import get_session
from .phone import normalize_phone
from .regions import region_index

router = APIRouter(prefix="/agents", tags=["Field agents"])


class AgentIn(BaseModel):
    full_name: str = Field(min_length=2, max_length=120)
    phone: str
    region_id: str
    role: str = Field(default="community health worker", max_length=40)
    email: str | None = Field(default=None, max_length=150)
    active: bool = True


class AgentUpdate(BaseModel):
    full_name: str | None = Field(default=None, min_length=2, max_length=120)
    phone: str | None = None
    region_id: str | None = None
    role: str | None = Field(default=None, max_length=40)
    email: str | None = Field(default=None, max_length=150)
    active: bool | None = None


def _check_region(region_id: str) -> None:
    if region_id not in region_index():
        raise HTTPException(status_code=422, detail={"code": "UNKNOWN_REGION", "message": f"Unknown region '{region_id}'."})


def _check_phone(raw: str) -> str:
    phone = normalize_phone(raw)
    if phone is None:
        raise HTTPException(status_code=422, detail={"code": "INVALID_PHONE", "message": "Invalid Madagascar mobile number."})
    return phone


@router.get("")
async def list_agents(
    region_id: str | None = None,
    active: bool | None = None,
    q: str | None = Query(default=None, max_length=80),
    approval: str | None = Query(default=None, pattern="^(pending|approved|rejected)$"),
    user: dict[str, Any] = Depends(current_user),
    db: AsyncSession = Depends(get_session),
):
    await deny_agent(db, user)
    where, params = ["TRUE"], {}
    if approval:
        where.append("a.status = :approval")
        params["approval"] = approval
    if region_id:
        where.append("a.region_id = :region")
        params["region"] = region_id
    if active is not None:
        where.append("a.active = :active")
        params["active"] = active
    if q:
        where.append("(a.full_name ILIKE :q OR a.phone LIKE :q)")
        params["q"] = f"%{q}%"
    sql = f"""
        SELECT a.id, a.full_name, a.phone, a.region_id, a.role, a.email, a.active, a.created_at,
               a.status, a.origin, a.user_id, u.username AS account_username, a.facility, a.district, a.commune,
               COALESCE(r.total, 0) AS reports_total, COALESCE(r.accepted, 0) AS reports_accepted,
               COALESCE(r.flagged, 0) AS reports_flagged, COALESCE(r.rejected, 0) AS reports_rejected,
               r.last_report, COALESCE(d.received, 0) AS alerts_received
        FROM fo_agents a
        LEFT JOIN users u ON u.id = a.user_id
        LEFT JOIN (
            SELECT agent_id, COUNT(*) AS total,
                   COUNT(*) FILTER (WHERE filter_status = 'accepted') AS accepted,
                   COUNT(*) FILTER (WHERE filter_status = 'flagged') AS flagged,
                   COUNT(*) FILTER (WHERE filter_status = 'rejected') AS rejected,
                   MAX(created_at) AS last_report
            FROM fo_field_reports GROUP BY agent_id
        ) r ON r.agent_id = a.id
        LEFT JOIN (
            SELECT agent_id, COUNT(*) AS received FROM fo_dispatch_recipients WHERE status = 'queued' GROUP BY agent_id
        ) d ON d.agent_id = a.id
        WHERE {' AND '.join(where)}
        ORDER BY a.full_name"""
    rows = (await db.execute(text(sql), params)).all()
    return {"items": [dict(r._mapping) for r in rows]}


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_agent(body: AgentIn, _: dict[str, Any] = Depends(require_admin), db: AsyncSession = Depends(get_session)):
    _check_region(body.region_id)
    phone = _check_phone(body.phone)
    try:
        row = (
            await db.execute(
                text(
                    """INSERT INTO fo_agents (full_name, phone, region_id, role, email, active)
                       VALUES (:n, :p, :r, :ro, :e, :a) RETURNING id"""
                ),
                {"n": body.full_name.strip(), "p": phone, "r": body.region_id, "ro": body.role, "e": body.email, "a": body.active},
            )
        ).first()
        await db.commit()
    except IntegrityError:
        await db.rollback()
        raise HTTPException(status_code=409, detail={"code": "PHONE_ALREADY_USED", "message": "This phone number is already registered."})
    return {"id": row.id, "phone": phone}


@router.put("/{agent_id}")
async def update_agent(agent_id: int, body: AgentUpdate, _: dict[str, Any] = Depends(require_admin), db: AsyncSession = Depends(get_session)):
    fields = body.model_dump(exclude_unset=True)
    if "region_id" in fields:
        _check_region(fields["region_id"])
    if "phone" in fields:
        fields["phone"] = _check_phone(fields["phone"])
    if not fields:
        raise HTTPException(status_code=422, detail={"code": "NO_FIELD", "message": "No field to update."})
    sets = ", ".join(f"{key} = :{key}" for key in fields)
    try:
        result = await db.execute(
            text(f"UPDATE fo_agents SET {sets}, updated_at = NOW() WHERE id = :id"), {**fields, "id": agent_id}
        )
        if "region_id" in fields:  # the account of the agent always belongs to the region of his profile
            await db.execute(text("UPDATE users SET region_id = :r WHERE id = (SELECT user_id FROM fo_agents WHERE id = :id)"), {"r": fields["region_id"], "id": agent_id})
        await db.commit()
    except IntegrityError:
        await db.rollback()
        raise HTTPException(status_code=409, detail={"code": "PHONE_ALREADY_USED", "message": "This phone number is already registered."})
    if result.rowcount == 0:
        raise HTTPException(status_code=404, detail={"code": "AGENT_NOT_FOUND", "message": "Agent not found."})
    return {"id": agent_id, "updated": list(fields)}


@router.delete("/{agent_id}")
async def deactivate_agent(agent_id: int, _: dict[str, Any] = Depends(require_admin), db: AsyncSession = Depends(get_session)):
    result = await db.execute(text("UPDATE fo_agents SET active = FALSE, updated_at = NOW() WHERE id = :id"), {"id": agent_id})
    await db.commit()
    if result.rowcount == 0:
        raise HTTPException(status_code=404, detail={"code": "AGENT_NOT_FOUND", "message": "Agent not found."})
    return {"id": agent_id, "active": False}


class ApprovalIn(BaseModel):
    decision: str = Field(pattern="^(approve|reject)$")


@router.post("/{agent_id}/approval")
async def decide_agent_request(agent_id: int, body: ApprovalIn, user: dict[str, Any] = Depends(require_writer), db: AsyncSession = Depends(get_session)):
    """Approve or reject a field-agent access request (administrators, national and regional coordinators)."""
    row = (await db.execute(text("SELECT id, region_id, user_id, origin, status FROM fo_agents WHERE id = :i"), {"i": agent_id})).first()
    if row is None:
        raise HTTPException(status_code=404, detail={"code": "AGENT_NOT_FOUND", "message": "Agent not found."})
    if user["role"] == "regional" and user.get("region") != row.region_id:
        raise HTTPException(status_code=403, detail={"code": "ACCESS_DENIED", "message": "You can only decide on requests of your own region."})
    if row.status != "pending":
        raise HTTPException(status_code=409, detail={"code": "ALREADY_HANDLED", "message": "This request was already processed."})
    if body.decision == "approve":
        await db.execute(text("UPDATE fo_agents SET status = 'approved', active = TRUE, updated_at = NOW() WHERE id = :i"), {"i": agent_id})
        if row.user_id:
            await db.execute(text("UPDATE users SET is_active = TRUE WHERE id = :u"), {"u": row.user_id})
        result = "approved"
    elif row.origin == "signup":
        await db.execute(text("UPDATE fo_agents SET status = 'rejected', active = FALSE, updated_at = NOW() WHERE id = :i"), {"i": agent_id})
        if row.user_id:
            await db.execute(text("UPDATE users SET is_active = FALSE WHERE id = :u"), {"u": row.user_id})
        result = "rejected"
    else:
        # a contact created by an administrator stays a valid SMS contact; only the account link is dropped
        await db.execute(text("UPDATE fo_agents SET status = 'approved', user_id = NULL, updated_at = NOW() WHERE id = :i"), {"i": agent_id})
        if row.user_id:
            await db.execute(text("UPDATE users SET is_active = FALSE WHERE id = :u"), {"u": row.user_id})
        result = "rejected"
    await db.commit()
    return {"id": agent_id, "status": result}


class AgentAccountIn(BaseModel):
    full_name: str = Field(min_length=2, max_length=120)
    phone: str
    username: str = Field(min_length=3, max_length=50, pattern=r"^[A-Za-z0-9_.-]+$")
    email: str = Field(max_length=150, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    password: str = Field(min_length=8, max_length=72)
    region_id: str = Field(min_length=1)          # required: the agent is attached to this region
    role: str = Field(default="community health worker", max_length=40)
    facility: str | None = Field(default=None, max_length=120)


@router.post("/accounts", status_code=status.HTTP_201_CREATED)
async def create_account(body: AgentAccountIn, user: dict[str, Any] = Depends(require_writer), db: AsyncSession = Depends(get_session)):
    """Create a field-agent account (user + agent profile, approved and active) in the chosen region.
    A regional coordinator can only create accounts in his own region."""
    if user["role"] == "regional" and user.get("region") != body.region_id:
        raise HTTPException(status_code=403, detail={"code": "ACCESS_DENIED", "message": "You can only create agents in your own region."})
    try:
        result = await create_agent_account(db, **body.model_dump())
        await db.commit()
    except AccountError as exc:
        await db.rollback()
        raise HTTPException(status_code=exc.status, detail={"code": exc.code, "message": exc.message})
    except IntegrityError:
        await db.rollback()
        raise HTTPException(status_code=409, detail={"code": "ACCOUNT_ALREADY_EXISTS", "message": "This account or phone number is already registered."})
    return result
