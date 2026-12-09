"""Field-agent portal: self-registration, personal profile, regional overview, own alerts and reports.

Design choices
    * Agents sign in with a read-only ("viewer") account, so the role enumeration shared with the
      existing application is untouched. The link between the account and the agent profile is
      fo_agents.user_id.
    * A new account stays inactive until an administrator or a coordinator approves the request.
    * An agent never reads other agents' data: personal reports, own alerts and regional aggregates only.
"""
from __future__ import annotations

import hmac
import os
import re
import time
from datetime import date
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from .api_field_reports import _SELECT, _filters, _shape, fetch_report_detail
from .auth import agent_of, current_user
from .db import as_json, get_session
from .inbound import store_report
from .phone import normalize_phone
from .predictions import latest_snapshots
from .regions import region_index, region_name
from .reports_schema import ReportIn, to_parsed

router = APIRouter(tags=["Agent portal"])

_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_attempts: dict[str, list[float]] = {}


def _throttle(key: str, limit: int = 20, window: int = 3600) -> None:
    now = time.time()
    recent = [t for t in _attempts.get(key, []) if now - t < window]
    if len(recent) >= limit:
        raise HTTPException(status_code=429, detail={"code": "TOO_MANY_ATTEMPTS", "message": "Too many requests. Try again later."})
    recent.append(now)
    _attempts[key] = recent


def _hash(password: str) -> str:
    try:
        from security.password import hash_password

        return hash_password(password)
    except ImportError:  # pragma: no cover - fallback when the project helper moves
        from passlib.context import CryptContext

        return CryptContext(schemes=["bcrypt"], deprecated="auto").hash(password)


class SignupIn(BaseModel):
    full_name: str = Field(min_length=2, max_length=120)
    username: str = Field(min_length=3, max_length=50, pattern=r"^[A-Za-z0-9_.-]+$")
    email: str = Field(max_length=150)
    password: str = Field(min_length=8, max_length=72)
    phone: str
    region_id: str
    facility: str | None = Field(default=None, max_length=120)
    district: str | None = Field(default=None, max_length=80)
    commune: str | None = Field(default=None, max_length=80)
    invite_code: str | None = Field(default=None, max_length=64)

    @field_validator("email")
    @classmethod
    def _email(cls, value: str) -> str:
        if not _EMAIL.match(value.strip()):
            raise ValueError("Invalid email address")
        return value.strip().lower()

    @field_validator("password")
    @classmethod
    def _password(cls, value: str) -> str:
        if not (re.search(r"[A-Za-z]", value) and re.search(r"\d", value)):
            raise ValueError("The password must contain letters and digits")
        return value


@router.post("/agent-signup", status_code=201)
async def agent_signup(body: SignupIn, request: Request, db: AsyncSession = Depends(get_session)):
    """Public. Creates an inactive account and a pending agent profile that a coordinator must approve."""
    _throttle(request.client.host if request.client else "unknown")
    expected = os.getenv("FIELDOPS_AGENT_INVITE_CODE", "")
    if expected and not hmac.compare_digest(expected, body.invite_code or ""):
        raise HTTPException(status_code=403, detail={"code": "INVALID_INVITATION", "message": "Invalid invitation code."})
    if body.region_id not in region_index():
        raise HTTPException(status_code=422, detail={"code": "UNKNOWN_REGION", "message": "Unknown region."})
    phone = normalize_phone(body.phone)
    if phone is None:
        raise HTTPException(status_code=422, detail={"code": "INVALID_PHONE", "message": "Invalid Madagascar mobile number."})

    taken = (
        await db.execute(
            text("SELECT 1 FROM users WHERE lower(username) = lower(:u) OR lower(email) = lower(:e)"),
            {"u": body.username, "e": body.email},
        )
    ).first()
    if taken:
        raise HTTPException(status_code=409, detail={"code": "ACCOUNT_ALREADY_EXISTS", "message": "This username or email is already registered."})
    existing = (await db.execute(text("SELECT id, user_id, region_id FROM fo_agents WHERE phone = :p"), {"p": phone})).first()
    if existing is not None and existing.user_id is not None:
        raise HTTPException(status_code=409, detail={"code": "PHONE_ALREADY_USED", "message": "This phone number already has an account."})

    columns = {
        r[0]
        for r in (
            await db.execute(text("SELECT column_name FROM information_schema.columns WHERE table_name = 'users' AND table_schema = current_schema()"))
        ).all()
    }
    cols = ["username", "email", "hashed_password", "role", "region_id", "is_active"]
    marks = [":username", ":email", ":hash", "'viewer'", ":region", "FALSE"]
    params: dict[str, Any] = {"username": body.username, "email": body.email, "hash": _hash(body.password), "region": body.region_id}
    if "full_name" in columns:  # shown in the application menu
        cols.append("full_name"); marks.append(":full_name"); params["full_name"] = body.full_name.strip()
    if "organisation" in columns and body.facility:
        cols.append("organisation"); marks.append(":organisation"); params["organisation"] = body.facility
    for extra in ("created_at", "updated_at"):
        if extra in columns:
            cols.append(extra); marks.append("NOW()")
    try:
        user_row = (await db.execute(text(f"INSERT INTO users ({', '.join(cols)}) VALUES ({', '.join(marks)}) RETURNING id"), params)).first()
        if existing is not None:  # claim of a contact created by an administrator: kept active for SMS
            await db.execute(
                text("UPDATE fo_agents SET user_id = :u, status = 'pending', email = COALESCE(email, :e), updated_at = NOW() WHERE id = :i"),
                {"u": user_row.id, "e": body.email, "i": existing.id},
            )
        else:
            await db.execute(
                text(
                    """INSERT INTO fo_agents (full_name, phone, region_id, email, active, status, origin, user_id, facility, district, commune)
                       VALUES (:n, :p, :r, :e, FALSE, 'pending', 'signup', :u, :f, :d, :c)"""
                ),
                {"n": body.full_name.strip(), "p": phone, "r": body.region_id, "e": body.email, "u": user_row.id,
                 "f": body.facility, "d": body.district, "c": body.commune},
            )
        await db.commit()
    except IntegrityError:
        await db.rollback()
        raise HTTPException(status_code=409, detail={"code": "ACCOUNT_ALREADY_EXISTS", "message": "This account or phone number is already registered, or the region is not available yet."})
    return {"status": "pending", "message": "Your request was received. You can sign in once a coordinator has approved it."}


async def require_agent(user: dict[str, Any] = Depends(current_user), db: AsyncSession = Depends(get_session)) -> dict[str, Any]:
    agent = await agent_of(db, user)
    if agent is None or agent["status"] != "approved" or not agent["active"]:
        raise HTTPException(status_code=403, detail={"code": "NOT_AN_AGENT", "message": "This account is not an approved field agent."})
    agent["username"] = user["username"]
    agent["user"] = user
    return agent


@router.get("/me")
async def me(user: dict[str, Any] = Depends(current_user), db: AsyncSession = Depends(get_session)):
    agent = await agent_of(db, user)
    region_id = agent["region_id"] if agent else user.get("region")
    return {
        "user": {"id": user["id"], "username": user["username"], "role": user["role"], "region": user.get("region")},
        "agent": agent,
        "region": {"id": region_id, "name": region_name(region_id)} if region_id else None,
    }


@router.get("/me/overview")
async def my_overview(agent: dict[str, Any] = Depends(require_agent), db: AsyncSession = Depends(get_session)):
    rid = agent["region_id"]
    snap = (await latest_snapshots(db)).get(rid, {})
    risk = {
        kind: {"level": s["level"], "score": s["score"], "value": s["value"], "created_at": s["created_at"]}
        for kind, s in snap.items()
    }
    alerts = (
        await db.execute(
            text("SELECT id, kind, level, headline, status, updated_at FROM fo_alerts WHERE region_id = :r AND status <> 'closed' ORDER BY updated_at DESC"),
            {"r": rid},
        )
    ).all()
    weekly = (
        await db.execute(
            text(
                """SELECT iso_year, iso_week, SUM(cases_confirmed) AS cases, SUM(tests_done) AS tests, SUM(deaths) AS deaths,
                          COUNT(*) AS reports
                   FROM fo_field_reports
                   WHERE region_id = :r AND filter_status = 'accepted' AND COALESCE(report_type, 'weekly') = 'weekly'
                     AND report_date >= CURRENT_DATE - 84
                   GROUP BY iso_year, iso_week ORDER BY iso_year, iso_week"""
            ),
            {"r": rid},
        )
    ).all()
    mine = {r.filter_status: r.n for r in (await db.execute(text("SELECT filter_status, COUNT(*) AS n FROM fo_field_reports WHERE agent_id = :a GROUP BY filter_status"), {"a": agent["id"]})).all()}
    last = (
        await db.execute(
            text("SELECT id, report_date, iso_week, filter_status, report_type FROM fo_field_reports WHERE agent_id = :a ORDER BY created_at DESC LIMIT 1"),
            {"a": agent["id"]},
        )
    ).first()
    iso = date.today().isocalendar()
    done = (
        await db.execute(
            text(
                """SELECT 1 FROM fo_field_reports WHERE agent_id = :a AND iso_year = :y AND iso_week = :w
                   AND COALESCE(report_type, 'weekly') = 'weekly' AND filter_status <> 'rejected' LIMIT 1"""
            ),
            {"a": agent["id"], "y": iso[0], "w": iso[1]},
        )
    ).first()
    return {
        "agent": agent,
        "region": {"id": rid, "name": region_name(rid)},
        "risk": risk,
        "alerts": [dict(a._mapping) for a in alerts],
        "weekly": [{"iso_year": w.iso_year, "iso_week": w.iso_week, "cases": int(w.cases or 0), "tests": int(w.tests or 0),
                    "deaths": int(w.deaths or 0), "reports": w.reports} for w in weekly],
        "my_reports": {"accepted": mine.get("accepted", 0), "flagged": mine.get("flagged", 0), "rejected": mine.get("rejected", 0)},
        "last_report": dict(last._mapping) if last else None,
        "current_week": {"iso_year": iso[0], "iso_week": iso[1], "submitted": done is not None},
    }


@router.get("/me/alerts")
async def my_alerts(agent: dict[str, Any] = Depends(require_agent), db: AsyncSession = Depends(get_session)):
    rid = agent["region_id"]
    alerts = (
        await db.execute(
            text(
                """SELECT id, kind, level, headline, status, created_at, updated_at FROM fo_alerts
                   WHERE region_id = :r AND updated_at > NOW() - INTERVAL '90 days' ORDER BY updated_at DESC LIMIT 100"""
            ),
            {"r": rid},
        )
    ).all()
    received = (
        await db.execute(
            text(
                """SELECT d.id, d.kind, d.level, d.message, d.created_at, r.status
                   FROM fo_dispatch_recipients r JOIN fo_dispatches d ON d.id = r.dispatch_id
                   WHERE r.agent_id = :a ORDER BY d.created_at DESC LIMIT 50"""
            ),
            {"a": agent["id"]},
        )
    ).all()
    return {"alerts": [dict(a._mapping) for a in alerts], "messages": [dict(m._mapping) for m in received]}


@router.get("/me/recipes")
async def my_recipes(agent: dict[str, Any] = Depends(require_agent), db: AsyncSession = Depends(get_session)):
    """Recipes sent to this agent by SMS, with the full text (the SMS only holds a short version)."""
    rows = (
        await db.execute(
            text(
                """SELECT r.id, r.name, r.target_population, r.ingredients, r.preparation, r.nutritional_value,
                          d.created_at AS sent_at, x.status AS sms_status
                   FROM fo_dispatch_recipients x
                   JOIN fo_dispatches d ON d.id = x.dispatch_id
                   JOIN fo_recipes r ON r.id = d.recipe_id
                   WHERE x.agent_id = :a ORDER BY d.created_at DESC LIMIT 50"""
            ),
            {"a": agent["id"]},
        )
    ).all()
    items = []
    for row in rows:
        item = dict(row._mapping)
        item["ingredients"] = as_json(item["ingredients"])
        items.append(item)
    return {"items": items}


@router.get("/me/reports")
async def my_reports(
    limit: int = Query(default=30, ge=1, le=200), offset: int = Query(default=0, ge=0),
    agent: dict[str, Any] = Depends(require_agent), db: AsyncSession = Depends(get_session),
):
    where, params = _filters(None, agent["id"], None, None, None, None, None, None)
    total = (await db.execute(text(f"SELECT COUNT(*) FROM fo_field_reports f LEFT JOIN fo_agents a ON a.id = f.agent_id WHERE {where}"), params)).scalar_one()
    rows = (await db.execute(text(f"{_SELECT} WHERE {where} ORDER BY f.created_at DESC, f.id DESC LIMIT :limit OFFSET :offset"), {**params, "limit": limit, "offset": offset})).all()
    return {"total": total, "items": [_shape(r) for r in rows]}


@router.get("/me/reports/{report_id}")
async def my_report_detail(report_id: int, agent: dict[str, Any] = Depends(require_agent), db: AsyncSession = Depends(get_session)):
    return await fetch_report_detail(db, report_id, agent["user"])


@router.post("/me/reports", status_code=201)
async def submit_my_report(body: ReportIn, agent: dict[str, Any] = Depends(require_agent), db: AsyncSession = Depends(get_session)):
    """The region and the author are always those of the signed-in agent."""
    body.region_id = agent["region_id"]
    for name in ("district", "commune", "facility"):
        if getattr(body, name) is None and agent.get(name):
            setattr(body, name, agent[name])
    return await store_report(db, to_parsed(body), agent, "WEB", agent["phone"], None, body.report_date, agent["username"])
