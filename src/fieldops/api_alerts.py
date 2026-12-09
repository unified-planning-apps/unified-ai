"""Prediction runs, dashboard, map, alerts and SMS dispatch endpoints."""
from __future__ import annotations

from datetime import date
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from .auth import current_user, deny_agent, require_admin
from .config import LEVEL_COLOR, LEVEL_LABEL, LEVELS, max_level
from .db import as_json, get_session
from .predictions import latest_run, latest_snapshots, start_run
from .recipes import compose_sms, generate_precautions, generate_recipes
from .regions import load_regions, region_index, region_name, short_code
from .dispatching import send_dispatch

router = APIRouter(tags=["Alerts and dispatch"])


@router.post("/predictions/run", status_code=202)
async def run_predictions(request: Request, user: dict[str, Any] = Depends(require_admin)):
    return await start_run(request.app, user["username"])


@router.get("/predictions/status")
async def predictions_status(_: dict[str, Any] = Depends(current_user), db: AsyncSession = Depends(get_session)):
    return {"run": await latest_run(db)}


def _combined(snap: dict[str, Any]) -> str | None:
    return max_level(snap.get("malaria", {}).get("level"), snap.get("nutrition", {}).get("level"))


_CLIMATE_LAYERS = {
    "suitability": ("suitability", "Climate suitability for malaria", "/100", "suit"),
    "rainfall": ("rain_28d_mm", "Rainfall, last 28 days", " mm", "rain"),
    "temperature": ("temp_mean_c", "Mean temperature, last 14 days", " C", "temp"),
}


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


async def _has_demo_data(db: AsyncSession) -> bool:
    try:
        return bool((await db.execute(text("SELECT EXISTS (SELECT 1 FROM malaria_observations WHERE source = 'DEMO_SYNTHETIC')"))).scalar())
    except Exception:  # noqa: BLE001 - the table may differ in other deployments
        await db.rollback()
        return False


@router.get("/map/risk")
async def map_risk(layer: str = Query(default="combined", pattern="^(malaria|nutrition|combined|suitability|rainfall|temperature)$"),
                   _: dict[str, Any] = Depends(current_user), db: AsyncSession = Depends(get_session)):
    snaps = await latest_snapshots(db)
    items = []
    for region in load_regions():
        snap = snaps.get(region["id"], {})
        m, n = snap.get("malaria", {}), snap.get("nutrition", {})
        climate = (m.get("payload") or {}).get("climate") or None
        m_t = None if m.get("score") is None else _clamp01(float(m["score"]))
        n_t = None if n.get("value") is None else _clamp01(float(n["value"]) / 20.0)
        level = _combined(snap) if layer == "combined" else snap.get(layer, {}).get("level") if layer in ("malaria", "nutrition") else None
        value = t = None
        if layer == "malaria" and m_t is not None:
            value, t = round(m_t * 100, 1), m_t
        elif layer == "nutrition" and n_t is not None:
            value, t = round(float(n["value"]), 1), n_t
        elif layer == "combined" and (m_t is not None or n_t is not None):
            parts = [(0.6, m_t), (0.4, n_t)]
            known = [(w, x) for w, x in parts if x is not None]
            t = sum(w * x for w, x in known) / sum(w for w, _x in known)
            value = round(t * 100, 1)
        elif layer in _CLIMATE_LAYERS and climate and climate.get(_CLIMATE_LAYERS[layer][0]) is not None:
            value = float(climate[_CLIMATE_LAYERS[layer][0]])
        items.append(
            {
                "region_id": region["id"],
                "name": region["name"],
                "latitude": region.get("latitude"),
                "longitude": region.get("longitude"),
                "population": region.get("population_2023"),
                "level": level,
                "level_label": LEVEL_LABEL.get(level),
                "color": LEVEL_COLOR.get(level),
                "malaria_level": m.get("level"),
                "malaria_score": m.get("score"),
                "nutrition_level": n.get("level"),
                "gam_pct": n.get("value"),
                "covered": bool((m.get("payload") or {}).get("covered", False)) if snap else None,
                "insufficient_data": bool((m.get("payload") or {}).get("insufficient_data", False)),
                "value": value,
                "t": t,
                "climate": climate,
            }
        )
    if layer in _CLIMATE_LAYERS:  # climate layers are scaled between the lowest and the highest region
        values = [i["value"] for i in items if i["value"] is not None]
        lo, hi = (min(values), max(values)) if values else (0.0, 1.0)
        span = (hi - lo) or 1.0
        for i in items:
            i["t"] = None if i["value"] is None else (i["value"] - lo) / span if layer != "suitability" else _clamp01(i["value"] / 100.0)
        scale = {"kind": _CLIMATE_LAYERS[layer][3], "label": _CLIMATE_LAYERS[layer][1], "unit": _CLIMATE_LAYERS[layer][2], "min": lo, "max": hi}
    else:
        scale = {"kind": "risk", "label": {"malaria": "Malaria risk score", "nutrition": "Predicted GAM", "combined": "Combined risk index"}[layer],
                 "unit": " %" if layer != "nutrition" else " % GAM", "min": 0.0, "max": 100.0 if layer != "nutrition" else 20.0}
    observed = max((i["climate"]["observed_until"] for i in items if i["climate"]), default=None)
    return {
        "layer": layer, "regions": items, "scale": scale, "climate_date": observed,
        "demo_data": await _has_demo_data(db),
        "legend": [{"level": lv, "label": LEVEL_LABEL[lv], "color": LEVEL_COLOR[lv]} for lv in LEVELS],
    }


@router.get("/dashboard/summary")
async def dashboard_summary(_: dict[str, Any] = Depends(current_user), db: AsyncSession = Depends(get_session)):
    snaps = await latest_snapshots(db)
    regions = load_regions()
    covered = sum(1 for r in regions if snaps.get(r["id"], {}).get("malaria", {}).get("payload", {}).get("covered"))
    high_malaria = sum(1 for s in snaps.values() if s.get("malaria", {}).get("level") in ("ORANGE", "ROUGE"))
    crisis_nutrition = sum(1 for s in snaps.values() if s.get("nutrition", {}).get("level") in ("ORANGE", "ROUGE"))
    by_level = {lv: 0 for lv in LEVELS}
    for snap in snaps.values():
        level = _combined(snap)
        if level:
            by_level[level] += 1
    alerts = (await db.execute(text("SELECT status, COUNT(*) AS n FROM fo_alerts WHERE status <> 'closed' GROUP BY status"))).all()
    field = (
        await db.execute(
            text(
                """SELECT COUNT(*) AS total,
                          COUNT(*) FILTER (WHERE filter_status = 'accepted') AS accepted,
                          COUNT(*) FILTER (WHERE filter_status = 'flagged') AS flagged,
                          COUNT(*) FILTER (WHERE filter_status = 'rejected') AS rejected
                   FROM fo_field_reports WHERE created_at > NOW() - INTERVAL '7 days'"""
            )
        )
    ).first()
    agents = (await db.execute(text("SELECT COUNT(*) FROM fo_agents WHERE active"))).scalar_one()
    top = []
    for region in regions:
        snap = snaps.get(region["id"], {})
        level = _combined(snap)
        if level:
            top.append(
                {
                    "region_id": region["id"], "name": region["name"], "combined_level": level,
                    "malaria_level": snap.get("malaria", {}).get("level"),
                    "malaria_score": snap.get("malaria", {}).get("score"),
                    "nutrition_level": snap.get("nutrition", {}).get("level"),
                    "gam_pct": snap.get("nutrition", {}).get("value"),
                }
            )
    top.sort(key=lambda r: (-LEVELS.index(r["combined_level"]), -(r["malaria_score"] or 0)))
    recent_alerts = (
        await db.execute(text("SELECT id, region_id, kind, level, headline, status, created_at, updated_at FROM fo_alerts WHERE status <> 'closed' ORDER BY updated_at DESC LIMIT 6"))
    ).all()
    recent_dispatches = (
        await db.execute(
            text(
                """SELECT d.id, d.region_id, d.kind, d.level, d.sent_by, d.created_at,
                          COUNT(r.id) FILTER (WHERE r.status = 'queued') AS delivered, COUNT(r.id) AS recipients
                   FROM fo_dispatches d LEFT JOIN fo_dispatch_recipients r ON r.dispatch_id = d.id
                   GROUP BY d.id ORDER BY d.created_at DESC LIMIT 5"""
            )
        )
    ).all()
    run_rows = (
        await db.execute(
            text(
                """SELECT r.id, COALESCE(r.finished_at, r.started_at) AS at,
                          COUNT(*) FILTER (WHERE s.kind = 'malaria' AND s.level IN ('ORANGE', 'ROUGE')) AS malaria_high,
                          COUNT(*) FILTER (WHERE s.kind = 'nutrition' AND s.level IN ('ORANGE', 'ROUGE')) AS nutrition_crisis,
                          AVG(s.score) FILTER (WHERE s.kind = 'malaria' AND s.score IS NOT NULL) AS mean_malaria_score
                   FROM fo_prediction_runs r JOIN fo_prediction_snapshots s ON s.run_id = r.id
                   WHERE r.status IN ('done', 'partial')
                   GROUP BY r.id ORDER BY r.id DESC LIMIT 12"""
            )
        )
    ).all()
    history = [
        {
            "run_id": row.id,
            "at": row.at.isoformat(),
            "malaria_high": row.malaria_high,
            "nutrition_crisis": row.nutrition_crisis,
            "mean_malaria_score": float(row.mean_malaria_score) if row.mean_malaria_score is not None else None,
        }
        for row in reversed(run_rows)
    ]
    deltas = None
    if len(history) >= 2:
        deltas = {
            "malaria_high": history[-1]["malaria_high"] - history[-2]["malaria_high"],
            "nutrition_crisis": history[-1]["nutrition_crisis"] - history[-2]["nutrition_crisis"],
        }
    return {
        "history": history,
        "deltas": deltas,
        "last_run": await latest_run(db),
        "regions_total": len(regions),
        "regions_covered": covered,
        "malaria_high_risk_regions": high_malaria,
        "nutrition_crisis_regions": crisis_nutrition,
        "regions_by_level": by_level,
        "alerts": {row.status: row.n for row in alerts},
        "alerts_open": sum(row.n for row in alerts),
        "field_reports_7d": dict(field._mapping),
        "active_agents": agents,
        "top_regions": top[:6],
        "recent_alerts": [dict(r._mapping) for r in recent_alerts],
        "recent_dispatches": [dict(r._mapping) for r in recent_dispatches],
    }


@router.get("/alerts")
async def list_alerts(
    status: str | None = Query(default=None, pattern="^(open|dispatched|closed)$"),
    region_id: str | None = None, kind: str | None = None, level: str | None = None,
    limit: int = Query(default=50, ge=1, le=200), offset: int = Query(default=0, ge=0),
    _: dict[str, Any] = Depends(current_user), db: AsyncSession = Depends(get_session),
):
    clauses, params = ["TRUE"], {}
    for column, value in (("a.status", status), ("a.region_id", region_id), ("a.kind", kind), ("a.level", level)):
        if value:
            key = column.split(".")[1]
            clauses.append(f"{column} = :{key}")
            params[key] = value
    where = " AND ".join(clauses)
    total = (await db.execute(text(f"SELECT COUNT(*) FROM fo_alerts a WHERE {where}"), params)).scalar_one()
    rows = (
        await db.execute(
            text(
                f"""SELECT a.id, a.region_id, a.kind, a.level, a.score, a.headline, a.status, a.details,
                           a.created_at, a.updated_at,
                           (SELECT COUNT(*) FROM fo_dispatches d WHERE d.alert_id = a.id) AS dispatch_count
                    FROM fo_alerts a WHERE {where}
                    ORDER BY CASE a.status WHEN 'closed' THEN 1 ELSE 0 END, a.updated_at DESC
                    LIMIT :limit OFFSET :offset"""
            ),
            {**params, "limit": limit, "offset": offset},
        )
    ).all()
    items = []
    for row in rows:
        item = dict(row._mapping)
        item["details"] = as_json(item["details"])
        item["region_name"] = region_name(row.region_id)
        items.append(item)
    return {"total": total, "items": items}


class DraftIn(BaseModel):
    region_id: str
    kind: str = Field(pattern="^(malaria|nutrition)$")
    level: str = Field(pattern="^(VERT|JAUNE|ORANGE|ROUGE)$")
    include_recipe: bool = True


@router.post("/alerts/draft")
async def draft_alert(body: DraftIn, user: dict[str, Any] = Depends(require_admin), db: AsyncSession = Depends(get_session)):
    """Build the suggested SMS text (precautions and, for nutrition, a recipe)."""
    if body.region_id not in region_index():
        raise HTTPException(status_code=422, detail={"code": "UNKNOWN_REGION", "message": "Unknown region."})
    name = region_name(body.region_id)
    precautions = await generate_precautions(body.kind, name, body.level)
    recipe = None
    if body.kind == "nutrition" and body.include_recipe:
        snaps = await latest_snapshots(db)
        gam = snaps.get(body.region_id, {}).get("nutrition", {}).get("value")
        saved = await generate_recipes(db, body.region_id, name, "children_6_23m", 1, gam, None, user["username"])
        recipe = saved[0] if saved else None
    # One language only: the SMS is written, sent and stored in English.
    message = compose_sms(body.level, body.kind, name, precautions, recipe["name"] if recipe else None)
    return {"message": message, "length": len(message), "precautions": precautions, "recipe": recipe}


class DispatchIn(BaseModel):
    alert_id: int | None = None
    region_id: str
    kind: str = Field(pattern="^(malaria|nutrition)$")
    level: str = Field(pattern="^(VERT|JAUNE|ORANGE|ROUGE)$")
    message: str = Field(min_length=10, max_length=480)          # the English text, sent to the agents and stored
    agent_ids: list[int] = Field(min_length=1, max_length=50)
    recipe_ids: list[int] = Field(default_factory=list)


@router.post("/alerts/dispatch")
async def dispatch_alert(body: DispatchIn, user: dict[str, Any] = Depends(require_admin), db: AsyncSession = Depends(get_session)):
    if body.region_id not in region_index():
        raise HTTPException(status_code=422, detail={"code": "UNKNOWN_REGION", "message": "Unknown region."})
    agents = (
        await db.execute(text("SELECT id, full_name, phone FROM fo_agents WHERE id = ANY(:ids) AND active"), {"ids": body.agent_ids})
    ).all()
    if not agents:
        raise HTTPException(status_code=422, detail={"code": "NO_RECIPIENT", "message": "No active agent among the selected recipients."})
    sent = await send_dispatch(
        db, alert_id=body.alert_id, region_id=body.region_id, kind=body.kind, level=body.level,
        message=body.message, sent_by=user["username"], agents=agents,
        recipe_id=body.recipe_ids[0] if body.recipe_ids else None,
    )
    dispatch_id, results = sent["dispatch_id"], sent["results"]
    if body.recipe_ids:
        await db.execute(
            text("UPDATE fo_recipes SET dispatch_id = :d, agent_id = :a WHERE id = ANY(:ids)"),
            {"d": dispatch_id, "a": agents[0].id if len(agents) == 1 else None, "ids": body.recipe_ids},
        )
    if body.alert_id and any(r["status"] == "queued" for r in results):
        await db.execute(text("UPDATE fo_alerts SET status = 'dispatched', updated_at = NOW() WHERE id = :id AND status = 'open'"), {"id": body.alert_id})
    await db.commit()
    return sent


@router.get("/dispatches")
async def list_dispatches(
    region_id: str | None = None, kind: str | None = None, agent_id: int | None = None,
    date_from: date | None = None, date_to: date | None = None,
    limit: int = Query(default=50, ge=1, le=200), offset: int = Query(default=0, ge=0),
    user: dict[str, Any] = Depends(current_user), db: AsyncSession = Depends(get_session),
):
    await deny_agent(db, user)
    clauses, params = ["TRUE"], {}
    if region_id:
        clauses.append("d.region_id = :region_id"); params["region_id"] = region_id
    if kind:
        clauses.append("d.kind = :kind"); params["kind"] = kind
    if agent_id:
        clauses.append("EXISTS (SELECT 1 FROM fo_dispatch_recipients x WHERE x.dispatch_id = d.id AND x.agent_id = :agent_id)"); params["agent_id"] = agent_id
    if date_from:
        clauses.append("d.created_at::date >= :date_from"); params["date_from"] = date_from
    if date_to:
        clauses.append("d.created_at::date <= :date_to"); params["date_to"] = date_to
    where = " AND ".join(clauses)
    total = (await db.execute(text(f"SELECT COUNT(*) FROM fo_dispatches d WHERE {where}"), params)).scalar_one()
    rows = (
        await db.execute(
            text(
                f"""SELECT d.id, d.alert_id, d.region_id, d.kind, d.level, d.message, d.sent_by, d.created_at,
                           COUNT(r.id) FILTER (WHERE r.status = 'queued') AS delivered, COUNT(r.id) AS recipients,
                           string_agg(a.full_name, ', ') AS agents
                    FROM fo_dispatches d
                    LEFT JOIN fo_dispatch_recipients r ON r.dispatch_id = d.id
                    LEFT JOIN fo_agents a ON a.id = r.agent_id
                    WHERE {where} GROUP BY d.id ORDER BY d.created_at DESC LIMIT :limit OFFSET :offset"""
            ),
            {**params, "limit": limit, "offset": offset},
        )
    ).all()
    items = [{**dict(r._mapping), "region_name": region_name(r.region_id)} for r in rows]
    return {"total": total, "items": items}


@router.get("/regions/{region_id}/status")
async def region_status(region_id: str, _: dict[str, Any] = Depends(current_user), db: AsyncSession = Depends(get_session)):
    """Everything the region page needs in one call."""
    region = region_index().get(region_id)
    if region is None:
        raise HTTPException(status_code=404, detail={"code": "UNKNOWN_REGION", "message": "Unknown region."})
    snap = (await latest_snapshots(db)).get(region_id, {})
    alerts = (
        await db.execute(
            text("SELECT id, kind, level, score, headline, status, updated_at FROM fo_alerts WHERE region_id = :r AND status <> 'closed' ORDER BY updated_at DESC"),
            {"r": region_id},
        )
    ).all()
    agents = (await db.execute(text("SELECT id, full_name, phone, role FROM fo_agents WHERE region_id = :r AND active ORDER BY full_name"), {"r": region_id})).all()
    dispatches = (
        await db.execute(
            text(
                """SELECT d.id, d.kind, d.level, d.message, d.sent_by, d.created_at,
                          COUNT(r.id) FILTER (WHERE r.status = 'queued') AS delivered, COUNT(r.id) AS recipients
                   FROM fo_dispatches d LEFT JOIN fo_dispatch_recipients r ON r.dispatch_id = d.id
                   WHERE d.region_id = :r GROUP BY d.id ORDER BY d.created_at DESC LIMIT 5"""
            ),
            {"r": region_id},
        )
    ).all()
    # The last runs of this region, oldest first, so that the page can show how the predictions evolved.
    past = (
        await db.execute(
            text(
                """SELECT kind, level, score, value, created_at FROM fo_prediction_snapshots
                   WHERE region_id = :r AND level IS NOT NULL ORDER BY created_at DESC, id DESC LIMIT 60"""
            ),
            {"r": region_id},
        )
    ).all()
    history: dict[str, list[dict[str, Any]]] = {"malaria": [], "nutrition": []}
    for row in past:
        bucket = history.get(row.kind)
        if bucket is not None and len(bucket) < 12:
            bucket.append({"at": row.created_at.isoformat(), "level": row.level,
                           "score": float(row.score) if row.score is not None else None,
                           "value": float(row.value) if row.value is not None else None})
    history = {kind: list(reversed(points)) for kind, points in history.items()}
    return {
        "region": {"id": region_id, "name": region["name"], "capital": region.get("capital"), "population": region.get("population_2023"),
                   "latitude": region.get("latitude"), "longitude": region.get("longitude")},
        "malaria": snap.get("malaria"),
        "nutrition": snap.get("nutrition"),
        "combined_level": _combined(snap),
        "alerts": [dict(a._mapping) for a in alerts],
        "agents": [dict(a._mapping) for a in agents],
        "recent_dispatches": [dict(d._mapping) for d in dispatches],
        "history": history,
    }
