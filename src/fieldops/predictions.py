"""Prediction runs: compute all regions, persist snapshots and maintain alerts."""
from __future__ import annotations

import asyncio
from datetime import date
from typing import Any

from loguru import logger
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from .climate import region_climate
from .config import ALERT_LEVELS, LEVEL_LABEL, normalize_level, nutrition_level
from .db import as_json, dumps, ensure_schema
from .regions import load_regions

_background: set[asyncio.Task] = set()
NUTRITION_HORIZON_DAYS = 14
PARALLEL_REGIONS = 3
MIN_TESTS_PER_WEEK = 20     # a weekly positivity based on fewer tests is too noisy to be used
MIN_HISTORY_WEEKS = 4
RECALIBRATED = "v6"


def is_recalibrated(model: Any) -> bool:
    """True when the loaded malaria model was trained with the coherent v6 synthetic world."""
    return (getattr(model, "_artefact", None) or {}).get("calibration") == RECALIBRATED


async def build_history(db: AsyncSession, region_id: str, population: float | None, weeks: int = 10) -> list[dict[str, Any]] | None:
    """Weekly history for the model lags, from the observations in the database.

    The model expects weekly incidence, test positivity and cases. Test positivity is observed directly;
    the two others are derived from it with the same relation as the training data
    (incidence per 1000 = 10 x positivity), until regional weekly counts (DHIS2) are available.
    """
    try:
        rows = (
            await db.execute(
                text(
                    """SELECT annee, semaine_iso, SUM(cas_confirmes) AS cases, SUM(tests_realises) AS tests
                       FROM malaria_observations
                       WHERE region_code = :r AND COALESCE(valide, TRUE)
                         AND date_debut_semaine >= CURRENT_DATE - CAST(:d AS INTEGER)
                       GROUP BY annee, semaine_iso ORDER BY annee, semaine_iso"""
                ),
                {"r": region_id, "d": weeks * 7 + 7},
            )
        ).all()
    except Exception as exc:  # noqa: BLE001
        logger.warning("No history for {}: {}", region_id, exc)
        await db.rollback()
        return None
    history: list[dict[str, Any]] = []
    for row in rows:
        tests = int(row.tests or 0)
        if tests < MIN_TESTS_PER_WEEK:
            continue
        positivity = min(0.85, max(0.0, int(row.cases or 0) / tests))
        incidence = positivity * 10.0
        history.append(
            {
                "annee": row.annee, "semaine_iso": row.semaine_iso, "taux_positivite": positivity,
                "incidence_hebdo": incidence, "cas_confirmes": int(incidence * (population or 500_000) / 1000),
            }
        )
    if len(history) < MIN_HISTORY_WEEKS:
        return None
    while len(history) < 8:  # the model reads lags 2, 4 and 8: repeat the oldest week rather than feed zeros
        history.insert(0, dict(history[0]))
    return history


async def start_run(app: Any, triggered_by: str) -> dict[str, Any]:
    """Create a run row and execute it in the background."""
    from src.database import AsyncSessionLocal

    await ensure_schema()  # a run can be the very first call after an installation
    regions = load_regions()
    async with AsyncSessionLocal() as db:
        running = (
            await db.execute(text("SELECT id FROM fo_prediction_runs WHERE status = 'running' ORDER BY id DESC LIMIT 1"))
        ).first()
        if running is not None:
            return {"run_id": running.id, "status": "running", "already_running": True}
        row = (
            await db.execute(
                text(
                    "INSERT INTO fo_prediction_runs (triggered_by, regions_total) VALUES (:u, :n) RETURNING id"
                ),
                {"u": triggered_by, "n": len(regions)},
            )
        ).first()
        await db.commit()
    task = asyncio.create_task(_execute(app, row.id))
    _background.add(task)
    task.add_done_callback(_background.discard)
    return {"run_id": row.id, "status": "running", "already_running": False}


async def _execute(app: Any, run_id: int) -> None:
    from src.database import AsyncSessionLocal

    week = date.today().isocalendar()[1]
    semaphore = asyncio.Semaphore(PARALLEL_REGIONS)
    results = await asyncio.gather(
        *[_process_region(app, run_id, region, week, semaphore) for region in load_regions()],
        return_exceptions=True,
    )
    failed = sum(1 for r in results if isinstance(r, Exception) or (isinstance(r, dict) and r.get("failed")))
    async with AsyncSessionLocal() as db:
        await db.execute(
            text(
                """UPDATE fo_prediction_runs
                   SET status = :s, finished_at = NOW(), regions_failed = :f
                   WHERE id = :id"""
            ),
            {"s": "done" if failed == 0 else "partial", "f": failed, "id": run_id},
        )
        await db.commit()
    logger.info("Prediction run {} finished ({} failed)", run_id, failed)


async def _process_region(app: Any, run_id: int, region: dict[str, Any], week: int, sem: asyncio.Semaphore) -> dict[str, Any]:
    from src.database import AsyncSessionLocal

    rid = region["id"]
    name = region.get("name", rid)
    async with sem:
        outcome: dict[str, Any] = {"region_id": rid, "failed": False}
        malaria = getattr(app.state, "malaria_model", None)
        nutrition = getattr(app.state, "nutrition_model", None)

        climate = await region_climate(rid, region.get("latitude"), region.get("longitude"))  # weather does not depend on model coverage
        m_level = m_score = None
        m_payload: dict[str, Any] = {"covered": False, "climate": climate}
        if malaria is not None and rid in getattr(malaria, "regions_data", {}):
            meteo = None
            if climate:
                meteo = {k: v for k, v in {"temp_moy_c": climate["temp_mean_c"], "precipitations_mm": climate["rain_week_avg_mm"], "humidite_pct": climate["humidity_pct"]}.items() if v is not None} or None
            history = None
            if is_recalibrated(malaria):
                async with AsyncSessionLocal() as hdb:
                    history = await build_history(hdb, rid, region.get("population_2023"))
            if is_recalibrated(malaria) and history is None:
                # No weekly observations: the model would read zeros as "no risk". Say so instead of guessing.
                m_payload = {"covered": True, "insufficient_data": True, "climate": climate, "history_weeks": 0, "calibrated": True}
            else:
                try:
                    raw = await asyncio.to_thread(malaria.predict_region, rid, week, meteo, history)
                    m_level = normalize_level(raw.get("niveau_alerte"))
                    m_score = float(raw.get("score_risque", 0.0))
                    m_payload = {
                        "covered": True,
                        "week": week,
                        "climate": climate,
                        "history_weeks": len(history) if history else 0,
                        "calibrated": is_recalibrated(malaria),
                        "model_version": raw.get("version_modele"),
                        "probabilities": raw.get("probabilites", {}),
                        "top_factors": raw.get("facteurs_shap", []),
                        "seasonal_factor": raw.get("facteur_saisonnier"),
                    }
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Malaria prediction failed for {}: {}", rid, exc)
                    m_payload = {"covered": True, "error": str(exc)}
                    outcome["failed"] = True

        n_level = n_score = gam = None
        n_payload: dict[str, Any] = {"covered": nutrition is not None}
        async with AsyncSessionLocal() as db:
            if nutrition is not None and m_payload.get("covered", False):
                try:
                    from src.preprocessing.feature_engineering import FeatureEngineer

                    features = await FeatureEngineer(db).build_nutrition_features(rid)
                    pred = await asyncio.to_thread(nutrition.predict, features, horizon_days=NUTRITION_HORIZON_DAYS)
                    gam = float(pred.get("gam_prevu_pct", 0.0))
                    n_score = float(pred.get("score_risque", 0.0))
                    n_level = nutrition_level(gam)
                    n_payload = {
                        "covered": True,
                        "horizon_days": NUTRITION_HORIZON_DAYS,
                        "gam_pct": gam,
                        "sam_pct": pred.get("sam_prevu_pct"),
                        "confidence_intervals": pred.get("intervalles_confiance", {}),
                        "vulnerable_populations": pred.get("populations_vulnerables", []),
                        "top_factors": pred.get("top_contributeurs", []),
                        "model_version": pred.get("modele_version"),
                    }
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Nutrition prediction failed for {}: {}", rid, exc)
                    n_payload = {"covered": True, "error": str(exc)}
                    outcome["failed"] = True
                    await db.rollback()

            for kind, level, score, value, payload in (
                ("malaria", m_level, m_score, None, m_payload),
                ("nutrition", n_level, n_score, gam, n_payload),
            ):
                await db.execute(
                    text(
                        """INSERT INTO fo_prediction_snapshots (run_id, region_id, kind, level, score, value, payload)
                           VALUES (:run, :r, :k, :lv, :sc, :val, CAST(:p AS JSONB))"""
                    ),
                    {"run": run_id, "r": rid, "k": kind, "lv": level, "sc": score, "val": value, "p": dumps(payload)},
                )
                if level is not None:
                    headline = f"{LEVEL_LABEL[level]} {kind} risk in {name}"
                    await sync_alert(db, rid, kind, level, score, headline, payload, run_id)
            await db.execute(
                text("UPDATE fo_prediction_runs SET regions_done = regions_done + 1 WHERE id = :id"),
                {"id": run_id},
            )
            await db.commit()
        return outcome


async def sync_alert(
    db: AsyncSession, region_id: str, kind: str, level: str, score: float | None,
    headline: str, details: dict[str, Any], run_id: int | None,
) -> None:
    active = (
        await db.execute(
            text("SELECT id FROM fo_alerts WHERE region_id = :r AND kind = :k AND status <> 'closed'"),
            {"r": region_id, "k": kind},
        )
    ).first()
    params = {"r": region_id, "k": kind, "lv": level, "sc": score, "h": headline, "d": dumps(details), "run": run_id}
    if level in ALERT_LEVELS:
        if active:
            await db.execute(
                text(
                    """UPDATE fo_alerts SET level = :lv, score = :sc, headline = :h,
                       details = CAST(:d AS JSONB), run_id = :run, updated_at = NOW() WHERE id = :id"""
                ),
                {**params, "id": active.id},
            )
        else:
            await db.execute(
                text(
                    """INSERT INTO fo_alerts (region_id, kind, level, score, headline, details, run_id)
                       VALUES (:r, :k, :lv, :sc, :h, CAST(:d AS JSONB), :run)"""
                ),
                params,
            )
    elif active:
        await db.execute(
            text("UPDATE fo_alerts SET status = 'closed', updated_at = NOW() WHERE id = :id"), {"id": active.id}
        )


async def latest_snapshots(db: AsyncSession) -> dict[str, dict[str, dict[str, Any]]]:
    rows = (
        await db.execute(
            text(
                """SELECT DISTINCT ON (region_id, kind)
                          region_id, kind, level, score, value, payload, created_at, run_id
                   FROM fo_prediction_snapshots
                   ORDER BY region_id, kind, created_at DESC, id DESC"""
            )
        )
    ).all()
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        out.setdefault(row.region_id, {})[row.kind] = {
            "level": row.level,
            "score": float(row.score) if row.score is not None else None,
            "value": float(row.value) if row.value is not None else None,
            "payload": as_json(row.payload),
            "created_at": row.created_at.isoformat(),
            "run_id": row.run_id,
        }
    return out


async def latest_run(db: AsyncSession) -> dict[str, Any] | None:
    row = (await db.execute(text("SELECT * FROM fo_prediction_runs ORDER BY id DESC LIMIT 1"))).first()
    if row is None:
        return None
    data = dict(row._mapping)
    for key in ("started_at", "finished_at"):
        if data.get(key) is not None:
            data[key] = data[key].isoformat()
    return data
