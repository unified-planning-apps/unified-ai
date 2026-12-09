"""Field report endpoints: web form, SMS webhook, simulator, listing and export."""
from __future__ import annotations

import csv
import io
import os
from datetime import date
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from .auth import WRITE_ROLES, agent_of, current_user, require_admin, require_writer
from .db import as_json, get_session, row_to_dict
from .inbound import process_sms, store_report
from .phone import normalize_phone
from .regions import region_index
from .reports_schema import ReportIn, to_parsed
from .sms import send_sms

router = APIRouter(tags=["Field reports"])


WebReportIn = ReportIn  # backward-compatible name


class ReviewIn(BaseModel):
    review_status: str = Field(pattern="^(pending|reviewed|resolved)$")


class SimulateIn(BaseModel):
    phone: str
    text: str = Field(min_length=1, max_length=400)
    send_reply: bool = False


def _filters(
    region_id: str | None, agent_id: int | None, source: str | None, filter_status: str | None,
    review_status: str | None, date_from: date | None, date_to: date | None, q: str | None,
) -> tuple[str, dict[str, Any]]:
    clauses, params = ["TRUE"], {}
    if region_id:
        clauses.append("f.region_id = :region_id"); params["region_id"] = region_id
    if agent_id:
        clauses.append("f.agent_id = :agent_id"); params["agent_id"] = agent_id
    if source:
        clauses.append("f.source = :source"); params["source"] = source
    if filter_status:
        clauses.append("f.filter_status = :filter_status"); params["filter_status"] = filter_status
    if review_status:
        clauses.append("f.review_status = :review_status"); params["review_status"] = review_status
    if date_from:
        clauses.append("f.report_date >= :date_from"); params["date_from"] = date_from
    if date_to:
        clauses.append("f.report_date <= :date_to"); params["date_to"] = date_to
    if q:
        clauses.append("(f.notes ILIKE :q OR f.raw_text ILIKE :q OR a.full_name ILIKE :q OR f.facility ILIKE :q OR f.village ILIKE :q)"); params["q"] = f"%{q}%"
    return " AND ".join(clauses), params


_SELECT = """SELECT f.id, f.region_id, f.agent_id, a.full_name AS agent_name, f.source, f.sender_phone,
                    f.report_type, f.report_date, f.iso_year, f.iso_week, f.district, f.commune, f.village, f.facility,
                    f.cases_confirmed, f.tests_done, f.deaths, f.tests_rdt, f.tests_microscopy, f.positive_rdt,
                    f.positive_microscopy, f.clinical_cases, f.severe_cases, f.referrals, f.pregnant_cases, f.act_treated,
                    f.screened_muac, f.sam_cases, f.mam_cases, f.oedema_cases, f.nutrition_referrals,
                    f.cases_by_age_sex, f.stockouts, f.event_summary, f.submitted_by,
                    f.notes, f.raw_text, f.filter_status, f.filter_reason, f.review_status, f.created_at,
                    (SELECT COUNT(*) FROM fo_report_cases c WHERE c.report_id = f.id) AS cases_listed
             FROM fo_field_reports f LEFT JOIN fo_agents a ON a.id = f.agent_id"""


def _shape(row: Any) -> dict[str, Any]:
    item = row_to_dict(row)
    item["stockouts"] = as_json(item.get("stockouts")) or []
    item["cases_by_age_sex"] = as_json(item.get("cases_by_age_sex"))
    return item


async def _scope(db: AsyncSession, user: dict[str, Any], agent_id: int | None, region_id: str | None) -> tuple[int | None, str | None]:
    """A field agent only ever sees the reports they wrote."""
    me = await agent_of(db, user)
    if me is not None:
        return me["id"], None
    return agent_id, region_id


@router.get("/field-reports")
async def list_field_reports(
    region_id: str | None = None, agent_id: int | None = None, source: str | None = None,
    filter_status: str | None = None, review_status: str | None = None,
    date_from: date | None = None, date_to: date | None = None, q: str | None = Query(default=None, max_length=80),
    limit: int = Query(default=50, ge=1, le=500), offset: int = Query(default=0, ge=0),
    user: dict[str, Any] = Depends(current_user), db: AsyncSession = Depends(get_session),
):
    agent_id, region_id = await _scope(db, user, agent_id, region_id)
    where, params = _filters(region_id, agent_id, source, filter_status, review_status, date_from, date_to, q)
    total = (await db.execute(text(f"SELECT COUNT(*) FROM fo_field_reports f LEFT JOIN fo_agents a ON a.id = f.agent_id WHERE {where}"), params)).scalar_one()
    rows = (await db.execute(text(f"{_SELECT} WHERE {where} ORDER BY f.created_at DESC, f.id DESC LIMIT :limit OFFSET :offset"), {**params, "limit": limit, "offset": offset})).all()
    return {"total": total, "items": [_shape(r) for r in rows]}


async def fetch_report_detail(db: AsyncSession, report_id: int, user: dict[str, Any]) -> dict[str, Any]:
    """One report with its individual cases. Case-level data is restricted to coordinators and to the author."""
    row = (await db.execute(text(f"{_SELECT} WHERE f.id = :i"), {"i": report_id})).first()
    if row is None:
        raise HTTPException(status_code=404, detail={"code": "REPORT_NOT_FOUND", "message": "Report not found."})
    item = _shape(row)
    me = await agent_of(db, user)
    if me is not None and item["agent_id"] != me["id"]:
        raise HTTPException(status_code=404, detail={"code": "REPORT_NOT_FOUND", "message": "Report not found."})
    allowed = user["role"] in WRITE_ROLES or me is not None
    cases: list[dict[str, Any]] = []
    if allowed:
        found = (await db.execute(text("SELECT * FROM fo_report_cases WHERE report_id = :i ORDER BY id"), {"i": report_id})).all()
        cases = [row_to_dict(c) for c in found]
    item["cases"] = cases
    item["cases_visible"] = allowed
    return item


@router.get("/field-reports/{report_id}")
async def get_field_report(report_id: int, user: dict[str, Any] = Depends(current_user), db: AsyncSession = Depends(get_session)):
    return await fetch_report_detail(db, report_id, user)


@router.get("/field-reports/export")
async def export_field_reports(
    format: str = Query(default="csv", pattern="^(csv|json)$"),
    region_id: str | None = None, agent_id: int | None = None, source: str | None = None,
    filter_status: str | None = None, review_status: str | None = None,
    date_from: date | None = None, date_to: date | None = None, q: str | None = None,
    user: dict[str, Any] = Depends(current_user), db: AsyncSession = Depends(get_session),
):
    agent_id, region_id = await _scope(db, user, agent_id, region_id)
    where, params = _filters(region_id, agent_id, source, filter_status, review_status, date_from, date_to, q)
    rows = (await db.execute(text(f"{_SELECT} WHERE {where} ORDER BY f.created_at DESC, f.id DESC"), params)).all()
    items = [_shape(r) for r in rows]
    if format == "json":
        from fastapi.encoders import jsonable_encoder

        return jsonable_encoder({"count": len(items), "items": items})
    columns = ["id", "report_date", "report_type", "region_id", "district", "commune", "village", "facility", "agent_name",
               "source", "sender_phone", "tests_rdt", "tests_microscopy", "positive_rdt", "positive_microscopy",
               "cases_confirmed", "tests_done", "clinical_cases", "severe_cases", "deaths", "referrals", "pregnant_cases",
               "act_treated", "screened_muac", "sam_cases", "mam_cases", "oedema_cases", "nutrition_referrals",
               "filter_status", "filter_reason", "review_status", "notes", "created_at"]
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(columns)
    for item in items:
        writer.writerow([item.get(c, "") if item.get(c) is not None else "" for c in columns])
    return Response(
        buffer.getvalue(), media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="field-reports-{date.today()}.csv"'},
    )


@router.post("/field-reports", status_code=201)
async def create_field_report(body: ReportIn, user: dict[str, Any] = Depends(require_writer), db: AsyncSession = Depends(get_session)):
    if body.region_id not in region_index():
        raise HTTPException(status_code=422, detail={"code": "UNKNOWN_REGION", "message": "Unknown region."})
    agent = None
    if body.agent_id:
        row = (await db.execute(text("SELECT id, full_name, phone, region_id, active FROM fo_agents WHERE id = :i"), {"i": body.agent_id})).first()
        if row is None:
            raise HTTPException(status_code=404, detail={"code": "AGENT_NOT_FOUND", "message": "Agent not found."})
        agent = dict(row._mapping)
    return await store_report(db, to_parsed(body), agent, "WEB", agent["phone"] if agent else None, None, body.report_date, user["username"])


@router.patch("/field-reports/{report_id}")
async def review_field_report(report_id: int, body: ReviewIn, _: dict[str, Any] = Depends(require_writer), db: AsyncSession = Depends(get_session)):
    result = await db.execute(text("UPDATE fo_field_reports SET review_status = :s WHERE id = :i"), {"s": body.review_status, "i": report_id})
    await db.commit()
    if result.rowcount == 0:
        raise HTTPException(status_code=404, detail={"code": "REPORT_NOT_FOUND", "message": "Report not found."})
    return {"id": report_id, "review_status": body.review_status}


def _first(data: dict[str, Any], keys: list[str]) -> str | None:
    lowered = {str(k).lower(): v for k, v in data.items()}
    for key in keys:
        if lowered.get(key):
            return str(lowered[key])
    return None


@router.post("/sms/inbound")
async def sms_inbound(request: Request, db: AsyncSession = Depends(get_session)):
    """Provider webhook. Optional shared secret via FIELDOPS_WEBHOOK_SECRET."""
    secret = os.getenv("FIELDOPS_WEBHOOK_SECRET")
    if secret and request.headers.get("x-webhook-secret") != secret:
        raise HTTPException(status_code=403, detail={"code": "ACCESS_DENIED", "message": "Invalid webhook secret."})
    content_type = request.headers.get("content-type", "")
    data = await request.json() if "json" in content_type else dict(await request.form())
    phone = _first(data, ["from", "sender", "phone", "msisdn", "from_number"])
    body = _first(data, ["text", "message", "body", "content"])
    if not body:
        raise HTTPException(status_code=422, detail={"code": "EMPTY_MESSAGE", "message": "No message text received."})
    result = await process_sms(db, phone, body)
    reply = result.pop("reply", None)
    if reply and os.getenv("FIELDOPS_SEND_REPLIES", "false").lower() == "true":
        target = normalize_phone(phone)
        if target:
            await send_sms(target, reply)
    return {"status": result["filter_status"], "report_id": result["id"], "reason": result.get("filter_reason")}


@router.post("/sms/simulate")
async def sms_simulate(body: SimulateIn, _: dict[str, Any] = Depends(require_admin), db: AsyncSession = Depends(get_session)):
    """Run the inbound pipeline from the web interface (demonstration and testing)."""
    result = await process_sms(db, body.phone, body.text)
    reply = result.pop("reply", None)
    reply_result = None
    if body.send_reply and reply and normalize_phone(body.phone):
        reply_result = await send_sms(normalize_phone(body.phone), reply)
    return {"result": result, "reply_text": reply, "reply_sent": bool(reply_result and reply_result.get("ok"))}
