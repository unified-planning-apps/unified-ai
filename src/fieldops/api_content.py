"""Recipes, report center, weather and stock endpoints."""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from .auth import current_user, require_admin, require_writer
from .config import MODEL_DATA_NOTICE
from .db import as_json, get_session
from .dispatching import send_dispatch
from .models_admin import TRAINERS, describe_models, start_retrain
from .predictions import latest_snapshots
from .recipes import TARGETS, compose_recipe_sms, generate_recipes, sms_segments
from .regions import load_regions, region_index, region_name
from .reports import REPORT_TYPES, build_report, to_csv, to_pdf
from .stocks import ASSUMPTIONS, region_stock, save_stock
from .weather import fetch_forecast, fetch_history

router = APIRouter(tags=["Content"])


# ----------------------------------------------------------------- recipes
class RecipeIn(BaseModel):
    region_id: str
    target: str = "children_6_23m"
    count: int = Field(default=2, ge=1, le=3)
    agent_id: int | None = None


@router.post("/recipes/generate", status_code=201)
async def recipes_generate(body: RecipeIn, user: dict[str, Any] = Depends(require_writer), db: AsyncSession = Depends(get_session)):
    if body.region_id not in region_index():
        raise HTTPException(status_code=422, detail={"code": "UNKNOWN_REGION", "message": "Unknown region."})
    if body.target not in TARGETS:
        raise HTTPException(status_code=422, detail={"code": "INVALID_TARGET", "message": f"Target must be one of {list(TARGETS)}."})
    snaps = await latest_snapshots(db)
    gam = snaps.get(body.region_id, {}).get("nutrition", {}).get("value")
    saved = await generate_recipes(db, body.region_id, region_name(body.region_id), body.target, body.count, gam, body.agent_id, user["username"])
    return {"items": saved}


@router.get("/recipes")
async def recipes_list(
    region_id: str | None = None, agent_id: int | None = None, source: str | None = None,
    date_from: date | None = None, date_to: date | None = None, q: str | None = Query(default=None, max_length=80),
    limit: int = Query(default=30, ge=1, le=100), offset: int = Query(default=0, ge=0),
    _: dict[str, Any] = Depends(current_user), db: AsyncSession = Depends(get_session),
):
    clauses, params = ["TRUE"], {}
    if region_id:
        clauses.append("r.region_id = :region_id"); params["region_id"] = region_id
    if agent_id:
        clauses.append("(r.agent_id = :agent_id OR EXISTS (SELECT 1 FROM fo_dispatch_recipients x WHERE x.dispatch_id = r.dispatch_id AND x.agent_id = :agent_id) OR EXISTS (SELECT 1 FROM fo_dispatches d2 JOIN fo_dispatch_recipients x2 ON x2.dispatch_id = d2.id WHERE d2.recipe_id = r.id AND x2.agent_id = :agent_id))"); params["agent_id"] = agent_id
    if source:
        clauses.append("r.source = :source"); params["source"] = source
    if date_from:
        clauses.append("r.created_at::date >= :date_from"); params["date_from"] = date_from
    if date_to:
        clauses.append("r.created_at::date <= :date_to"); params["date_to"] = date_to
    if q:
        clauses.append("(r.name ILIKE :q OR r.preparation ILIKE :q)"); params["q"] = f"%{q}%"
    where = " AND ".join(clauses)
    total = (await db.execute(text(f"SELECT COUNT(*) FROM fo_recipes r WHERE {where}"), params)).scalar_one()
    rows = (
        await db.execute(
            text(
                f"""SELECT r.id, r.region_id, r.agent_id, a.full_name AS agent_name, r.dispatch_id, r.name,
                           r.target_population, r.ingredients, r.preparation, r.nutritional_value, r.source,
                           r.context, r.created_by, r.created_at,
                           (SELECT string_agg(a2.full_name, ', ') FROM fo_dispatch_recipients dr
                              JOIN fo_agents a2 ON a2.id = dr.agent_id WHERE dr.dispatch_id = r.dispatch_id) AS dispatched_to,
                           (SELECT d.created_at FROM fo_dispatches d WHERE d.id = r.dispatch_id) AS sent_at,
                           (SELECT COUNT(*) FROM fo_dispatch_recipients dr3 WHERE dr3.dispatch_id = r.dispatch_id) AS sent_count
                    FROM fo_recipes r LEFT JOIN fo_agents a ON a.id = r.agent_id
                    WHERE {where} ORDER BY r.created_at DESC, r.id DESC LIMIT :limit OFFSET :offset"""
            ),
            {**params, "limit": limit, "offset": offset},
        )
    ).all()
    items = []
    for row in rows:
        item = dict(row._mapping)
        item["ingredients"] = as_json(item["ingredients"])
        item["context"] = as_json(item["context"])
        item["region_name"] = region_name(row.region_id)
        items.append(item)
    return {"total": total, "items": items}


async def _recipe_or_404(db: AsyncSession, recipe_id: int) -> dict[str, Any]:
    row = (
        await db.execute(
            text("SELECT id, region_id, name, target_population, ingredients, preparation, nutritional_value FROM fo_recipes WHERE id = :id"),
            {"id": recipe_id},
        )
    ).first()
    if row is None:
        raise HTTPException(status_code=404, detail={"code": "RECIPE_NOT_FOUND", "message": "Recipe not found."})
    recipe = dict(row._mapping)
    recipe["ingredients"] = as_json(recipe["ingredients"])
    return recipe


@router.get("/recipes/{recipe_id}/sms-draft")
async def recipe_sms_draft(recipe_id: int, _: dict[str, Any] = Depends(require_admin), db: AsyncSession = Depends(get_session)):
    """The recipe as an SMS, and the active agents of its region who can receive it."""
    recipe = await _recipe_or_404(db, recipe_id)
    agents = (
        await db.execute(text("SELECT id, full_name, phone FROM fo_agents WHERE region_id = :r AND active ORDER BY full_name"), {"r": recipe["region_id"]})
    ).all()
    message = compose_recipe_sms(recipe)
    return {
        "recipe_id": recipe["id"], "recipe_name": recipe["name"], "region_id": recipe["region_id"], "region_name": region_name(recipe["region_id"]),
        "message": message, "length": len(message), "segments": sms_segments(message),
        "agents": [dict(a._mapping) for a in agents],
    }


class RecipeDispatchIn(BaseModel):
    recipe_id: int
    message: str = Field(min_length=10, max_length=320)          # the English text, sent to the agents and stored
    agent_ids: list[int] = Field(min_length=1, max_length=50)


@router.post("/recipes/dispatch")
async def recipe_dispatch(body: RecipeDispatchIn, user: dict[str, Any] = Depends(require_admin), db: AsyncSession = Depends(get_session)):
    """Send a recipe by SMS to agents of the recipe's region. Agents of another region are ignored."""
    recipe = await _recipe_or_404(db, body.recipe_id)
    agents = (
        await db.execute(
            text("SELECT id, full_name, phone FROM fo_agents WHERE id = ANY(:ids) AND active AND region_id = :r"),
            {"ids": body.agent_ids, "r": recipe["region_id"]},
        )
    ).all()
    if not agents:
        raise HTTPException(status_code=422, detail={"code": "NO_RECIPIENT", "message": "No active agent of this region among the selected recipients."})
    sent = await send_dispatch(
        db, alert_id=None, region_id=recipe["region_id"], kind="recipe", level=None,
        message=body.message, sent_by=user["username"], agents=agents, recipe_id=recipe["id"],
    )
    await db.execute(text("UPDATE fo_recipes SET dispatch_id = :d WHERE id = :id"), {"d": sent["dispatch_id"], "id": recipe["id"]})
    await db.commit()
    return sent


# ------------------------------------------------------------ report center
class ReportIn(BaseModel):
    report_type: str
    region_id: str | None = None
    period_start: date | None = None
    period_end: date | None = None


@router.post("/report-center/generate", status_code=201)
async def report_generate(body: ReportIn, user: dict[str, Any] = Depends(require_writer), db: AsyncSession = Depends(get_session)):
    if body.report_type not in REPORT_TYPES:
        raise HTTPException(status_code=422, detail={"code": "INVALID_TYPE", "message": f"Type must be one of {list(REPORT_TYPES)}."})
    if body.region_id and body.region_id not in region_index():
        raise HTTPException(status_code=422, detail={"code": "UNKNOWN_REGION", "message": "Unknown region."})
    end = body.period_end or date.today()
    start = body.period_start or end - timedelta(days=7 if body.report_type == "malaria_weekly" else 30)
    if start > end:
        raise HTTPException(status_code=422, detail={"code": "INVALID_PERIOD", "message": "Start date is after end date."})
    content = await build_report(db, body.report_type, body.region_id, start, end)
    from .db import dumps

    row = (
        await db.execute(
            text(
                """INSERT INTO fo_report_archive (report_type, title, region_id, period_start, period_end, content, created_by)
                   VALUES (:t, :ti, :r, :s, :e, CAST(:c AS JSONB), :u) RETURNING id, created_at"""
            ),
            {"t": body.report_type, "ti": content["title"][:250], "r": body.region_id, "s": start, "e": end, "c": dumps(content), "u": user["username"]},
        )
    ).first()
    await db.commit()
    return {"id": row.id, "title": content["title"], "created_at": row.created_at.isoformat()}


@router.get("/report-center")
async def report_list(
    report_type: str | None = None, region_id: str | None = None,
    date_from: date | None = None, date_to: date | None = None, q: str | None = Query(default=None, max_length=80),
    limit: int = Query(default=30, ge=1, le=100), offset: int = Query(default=0, ge=0),
    _: dict[str, Any] = Depends(current_user), db: AsyncSession = Depends(get_session),
):
    clauses, params = ["TRUE"], {}
    if report_type:
        clauses.append("report_type = :report_type"); params["report_type"] = report_type
    if region_id:
        clauses.append("region_id = :region_id"); params["region_id"] = region_id
    if date_from:
        clauses.append("created_at::date >= :date_from"); params["date_from"] = date_from
    if date_to:
        clauses.append("created_at::date <= :date_to"); params["date_to"] = date_to
    if q:
        clauses.append("title ILIKE :q"); params["q"] = f"%{q}%"
    where = " AND ".join(clauses)
    total = (await db.execute(text(f"SELECT COUNT(*) FROM fo_report_archive WHERE {where}"), params)).scalar_one()
    rows = (
        await db.execute(
            text(f"SELECT id, report_type, title, region_id, period_start, period_end, created_by, created_at FROM fo_report_archive WHERE {where} ORDER BY created_at DESC LIMIT :limit OFFSET :offset"),
            {**params, "limit": limit, "offset": offset},
        )
    ).all()
    return {"total": total, "types": REPORT_TYPES, "items": [dict(r._mapping) for r in rows]}


async def _load_report(db: AsyncSession, report_id: int) -> dict[str, Any]:
    row = (await db.execute(text("SELECT content FROM fo_report_archive WHERE id = :i"), {"i": report_id})).first()
    if row is None:
        raise HTTPException(status_code=404, detail={"code": "REPORT_NOT_FOUND", "message": "Report not found."})
    return as_json(row.content)


@router.get("/report-center/{report_id}")
async def report_detail(report_id: int, _: dict[str, Any] = Depends(current_user), db: AsyncSession = Depends(get_session)):
    return await _load_report(db, report_id)


@router.get("/report-center/{report_id}/download")
async def report_download(report_id: int, format: str = Query(default="pdf", pattern="^(pdf|csv|json)$"),
                          _: dict[str, Any] = Depends(current_user), db: AsyncSession = Depends(get_session)):
    content = await _load_report(db, report_id)
    stem = f"healthshield-report-{report_id}"
    if format == "csv":
        return Response(to_csv(content), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{stem}.csv"'})
    if format == "json":
        from fastapi.encoders import jsonable_encoder

        return Response(__import__("json").dumps(jsonable_encoder(content), indent=2), media_type="application/json",
                        headers={"Content-Disposition": f'attachment; filename="{stem}.json"'})
    try:
        pdf = to_pdf(content)
    except ImportError:
        raise HTTPException(status_code=501, detail={"code": "PDF_UNAVAILABLE", "message": "Install reportlab to enable PDF export."})
    return Response(pdf, media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="{stem}.pdf"'})


# ------------------------------------------------------------------ weather
def _coords(region_id: str) -> tuple[float, float]:
    region = region_index().get(region_id)
    if region is None:
        raise HTTPException(status_code=404, detail={"code": "UNKNOWN_REGION", "message": "Unknown region."})
    return float(region["latitude"]), float(region["longitude"])


@router.get("/weather/{region_id}/forecast")
async def weather_forecast(region_id: str, days: int = Query(default=7, ge=1, le=16), _: dict[str, Any] = Depends(current_user)):
    lat, lon = _coords(region_id)
    try:
        return {"region_id": region_id, **await fetch_forecast(lat, lon, days)}
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail={"code": "WEATHER_UNAVAILABLE", "message": f"Forecast provider unreachable: {exc}"})


@router.get("/weather/{region_id}/history")
async def weather_history(region_id: str, days: int = Query(default=30, ge=7, le=120), _: dict[str, Any] = Depends(current_user)):
    lat, lon = _coords(region_id)
    try:
        return {"region_id": region_id, **await fetch_history(lat, lon, days)}
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail={"code": "WEATHER_UNAVAILABLE", "message": f"History provider unreachable: {exc}"})


# ------------------------------------------------------------------- stocks
class StockIn(BaseModel):
    quantities: dict[str, float]


@router.get("/stocks")
async def stocks_summary(_: dict[str, Any] = Depends(current_user), db: AsyncSession = Depends(get_session)):
    snaps = await latest_snapshots(db)
    items = []
    for region in load_regions():
        stock = await region_stock(db, region["id"], snaps.get(region["id"], {}).get("nutrition"))
        items.append({"region_id": region["id"], "name": region["name"], **{k: stock[k] for k in ("recorded", "sam_coverage_days", "mam_coverage_days", "sam_status", "mam_status")}})
    return {"assumptions": ASSUMPTIONS, "items": items}


@router.get("/stocks/{region_id}")
async def stock_detail(region_id: str, _: dict[str, Any] = Depends(current_user), db: AsyncSession = Depends(get_session)):
    if region_id not in region_index():
        raise HTTPException(status_code=404, detail={"code": "UNKNOWN_REGION", "message": "Unknown region."})
    snaps = await latest_snapshots(db)
    return {**await region_stock(db, region_id, snaps.get(region_id, {}).get("nutrition")), "assumptions": ASSUMPTIONS}


@router.put("/stocks/{region_id}")
async def stock_update(region_id: str, body: StockIn, user: dict[str, Any] = Depends(require_writer), db: AsyncSession = Depends(get_session)):
    if region_id not in region_index():
        raise HTTPException(status_code=404, detail={"code": "UNKNOWN_REGION", "message": "Unknown region."})
    try:
        await save_stock(db, region_id, body.quantities, user["username"])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"code": "INVALID_STOCK", "message": str(exc)})
    return {"region_id": region_id, "saved": len(body.quantities)}


# ------------------------------------------------------------------- models
@router.get("/models")
async def models_overview(request: Request, _: dict[str, Any] = Depends(current_user), db: AsyncSession = Depends(get_session)):
    jobs = (await db.execute(text("SELECT id, model_name, status, started_by, log_tail, started_at, finished_at FROM fo_model_jobs ORDER BY id DESC LIMIT 8"))).all()
    return {"models": describe_models(request.app), "data_notice": MODEL_DATA_NOTICE, "jobs": [dict(j._mapping) for j in jobs]}


@router.post("/models/{model_name}/retrain", status_code=202)
async def models_retrain(model_name: str, request: Request, user: dict[str, Any] = Depends(require_admin)):
    if model_name not in TRAINERS:
        raise HTTPException(status_code=404, detail={"code": "UNKNOWN_MODEL", "message": f"Unknown model. Choose from {list(TRAINERS)}."})
    return await start_retrain(request.app, model_name, user["username"])
