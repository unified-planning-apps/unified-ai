"""Model information and background retraining jobs."""
from __future__ import annotations

import asyncio
import collections
import os
import sys
from typing import Any

from loguru import logger
from sqlalchemy import text

from .config import MODEL_DATA_NOTICE
from .regions import PROJECT_ROOT

TRAINERS = {
    "malaria_weekly": "ml.training_scripts.train_malaria_weekly",
    "nutrition": "ml.training_scripts.train_nutrition",
}
_tasks: set[asyncio.Task] = set()


def describe_models(app: Any) -> list[dict[str, Any]]:
    malaria = getattr(app.state, "malaria_model", None)
    nutrition = getattr(app.state, "nutrition_model", None)
    items = [
        {
            "name": "malaria_weekly",
            "label": "Malaria weekly risk (XGBoost, 4 risk levels)",
            "loaded": malaria is not None,
            "version": getattr(malaria, "version", None),
            "metrics": dict(getattr(malaria, "metriques", {}) or {}),
            "feature_count": len(getattr(malaria, "feature_names", []) or []),
            "regions_covered": len(getattr(malaria, "regions_data", {}) or {}),
            "trained_at": None,
        }
    ]
    trained_at = getattr(nutrition, "_trained_at", None)
    items.append(
        {
            "name": "nutrition",
            "label": "Acute malnutrition (Random Forest + MLP ensemble)",
            "loaded": nutrition is not None,
            "version": getattr(nutrition, "MODEL_VERSION", None),
            "metrics": dict(getattr(nutrition, "_metrics", {}) or {}),
            "feature_count": len(getattr(nutrition, "_feature_names", []) or []),
            "regions_covered": None,
            "trained_at": trained_at.isoformat() if hasattr(trained_at, "isoformat") else trained_at,
        }
    )
    for item in items:
        item["trained_on_synthetic_data"] = True
        item["data_note"] = MODEL_DATA_NOTICE
    return items


async def start_retrain(app: Any, model_name: str, user: str) -> dict[str, Any]:
    from src.database import AsyncSessionLocal

    if model_name not in TRAINERS:
        raise ValueError(f"Unknown model '{model_name}'")
    async with AsyncSessionLocal() as db:
        running = (
            await db.execute(text("SELECT id FROM fo_model_jobs WHERE status = 'running' LIMIT 1"))
        ).first()
        if running is not None:
            return {"job_id": running.id, "status": "running", "already_running": True}
        row = (
            await db.execute(
                text("INSERT INTO fo_model_jobs (model_name, started_by) VALUES (:m, :u) RETURNING id"),
                {"m": model_name, "u": user},
            )
        ).first()
        await db.commit()
    task = asyncio.create_task(_run_job(app, row.id, model_name))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return {"job_id": row.id, "status": "running", "already_running": False}


async def _run_job(app: Any, job_id: int, model_name: str) -> None:
    from src.database import AsyncSessionLocal

    tail: collections.deque[str] = collections.deque(maxlen=40)
    env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT)}
    status = "failed"
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", TRAINERS[model_name],
            cwd=str(PROJECT_ROOT), env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )
        assert proc.stdout is not None
        counter = 0
        async for line in proc.stdout:
            tail.append(line.decode(errors="replace").rstrip())
            counter += 1
            if counter % 8 == 0:
                async with AsyncSessionLocal() as db:
                    await db.execute(text("UPDATE fo_model_jobs SET log_tail = :l WHERE id = :id"), {"l": "\n".join(tail), "id": job_id})
                    await db.commit()
        code = await proc.wait()
        if code == 0:
            _reload(app, model_name)
            status = "done"
    except Exception as exc:  # noqa: BLE001
        tail.append(f"Job error: {exc}")
        logger.error("Retraining job {} failed: {}", job_id, exc)
    async with AsyncSessionLocal() as db:
        await db.execute(
            text("UPDATE fo_model_jobs SET status = :s, log_tail = :l, finished_at = NOW() WHERE id = :id"),
            {"s": status, "l": "\n".join(tail), "id": job_id},
        )
        await db.commit()


def _reload(app: Any, model_name: str) -> None:
    if model_name == "malaria_weekly":
        from src.models.malaria_weekly_predictor import MalariaWeeklyPredictor

        app.state.malaria_model = MalariaWeeklyPredictor.load()
    else:
        from src.models.nutrition_predictor import NutritionPredictor

        app.state.nutrition_model = NutritionPredictor.load_latest()
