"""Schema creation and database session dependency for the field module."""
from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncGenerator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

DDL: list[str] = [
    """CREATE TABLE IF NOT EXISTS fo_agents (
        id SERIAL PRIMARY KEY,
        full_name VARCHAR(120) NOT NULL,
        phone VARCHAR(20) NOT NULL UNIQUE,
        region_id VARCHAR(10) NOT NULL,
        role VARCHAR(40) NOT NULL DEFAULT 'community health worker',
        email VARCHAR(150),
        active BOOLEAN NOT NULL DEFAULT TRUE,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )""",
    "CREATE INDEX IF NOT EXISTS ix_fo_agents_region ON fo_agents (region_id)",
    """CREATE TABLE IF NOT EXISTS fo_field_reports (
        id SERIAL PRIMARY KEY,
        agent_id INTEGER REFERENCES fo_agents(id) ON DELETE SET NULL,
        region_id VARCHAR(10) NOT NULL,
        source VARCHAR(12) NOT NULL,
        sender_phone VARCHAR(20),
        report_date DATE NOT NULL,
        iso_year SMALLINT NOT NULL,
        iso_week SMALLINT NOT NULL,
        cases_confirmed INTEGER,
        tests_done INTEGER,
        deaths INTEGER,
        notes TEXT,
        raw_text TEXT,
        filter_status VARCHAR(12) NOT NULL,
        filter_reason TEXT,
        review_status VARCHAR(12) NOT NULL DEFAULT 'pending',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )""",
    "CREATE INDEX IF NOT EXISTS ix_fo_reports_region ON fo_field_reports (region_id, created_at DESC)",
    "CREATE INDEX IF NOT EXISTS ix_fo_reports_agent ON fo_field_reports (agent_id)",
    """CREATE TABLE IF NOT EXISTS fo_prediction_runs (
        id SERIAL PRIMARY KEY,
        status VARCHAR(12) NOT NULL DEFAULT 'running',
        triggered_by VARCHAR(80),
        regions_total INTEGER NOT NULL DEFAULT 0,
        regions_done INTEGER NOT NULL DEFAULT 0,
        regions_failed INTEGER NOT NULL DEFAULT 0,
        notes TEXT,
        started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        finished_at TIMESTAMPTZ
    )""",
    """CREATE TABLE IF NOT EXISTS fo_prediction_snapshots (
        id SERIAL PRIMARY KEY,
        run_id INTEGER REFERENCES fo_prediction_runs(id) ON DELETE CASCADE,
        region_id VARCHAR(10) NOT NULL,
        kind VARCHAR(12) NOT NULL,
        level VARCHAR(8),
        score NUMERIC(7,4),
        value NUMERIC(8,3),
        payload JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )""",
    "CREATE INDEX IF NOT EXISTS ix_fo_snap_lookup ON fo_prediction_snapshots (region_id, kind, created_at DESC)",
    """CREATE TABLE IF NOT EXISTS fo_alerts (
        id SERIAL PRIMARY KEY,
        region_id VARCHAR(10) NOT NULL,
        kind VARCHAR(12) NOT NULL,
        level VARCHAR(8) NOT NULL,
        score NUMERIC(7,4),
        headline TEXT NOT NULL,
        details JSONB NOT NULL DEFAULT '{}'::jsonb,
        status VARCHAR(12) NOT NULL DEFAULT 'open',
        run_id INTEGER,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )""",
    "CREATE UNIQUE INDEX IF NOT EXISTS ux_fo_alerts_active ON fo_alerts (region_id, kind) WHERE status <> 'closed'",
    """CREATE TABLE IF NOT EXISTS fo_dispatches (
        id SERIAL PRIMARY KEY,
        alert_id INTEGER REFERENCES fo_alerts(id) ON DELETE SET NULL,
        region_id VARCHAR(10) NOT NULL,
        kind VARCHAR(12),
        level VARCHAR(8),
        message TEXT NOT NULL,
        sent_by VARCHAR(80),
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )""",
    """CREATE TABLE IF NOT EXISTS fo_dispatch_recipients (
        id SERIAL PRIMARY KEY,
        dispatch_id INTEGER NOT NULL REFERENCES fo_dispatches(id) ON DELETE CASCADE,
        agent_id INTEGER REFERENCES fo_agents(id) ON DELETE SET NULL,
        phone VARCHAR(20) NOT NULL,
        status VARCHAR(12) NOT NULL,
        provider_message_id VARCHAR(80),
        error TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )""",
    """CREATE TABLE IF NOT EXISTS fo_recipes (
        id SERIAL PRIMARY KEY,
        region_id VARCHAR(10) NOT NULL,
        agent_id INTEGER REFERENCES fo_agents(id) ON DELETE SET NULL,
        dispatch_id INTEGER REFERENCES fo_dispatches(id) ON DELETE SET NULL,
        name VARCHAR(200) NOT NULL,
        target_population VARCHAR(160),
        ingredients JSONB NOT NULL DEFAULT '[]'::jsonb,
        preparation TEXT,
        nutritional_value TEXT,
        source VARCHAR(12) NOT NULL,
        context JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_by VARCHAR(80),
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )""",
    "CREATE INDEX IF NOT EXISTS ix_fo_recipes_region ON fo_recipes (region_id, created_at DESC)",
    """CREATE TABLE IF NOT EXISTS fo_stock_levels (
        region_id VARCHAR(10) NOT NULL,
        item_code VARCHAR(40) NOT NULL,
        quantity NUMERIC(14,2) NOT NULL DEFAULT 0,
        updated_by VARCHAR(80),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        PRIMARY KEY (region_id, item_code)
    )""",
    """CREATE TABLE IF NOT EXISTS fo_report_archive (
        id SERIAL PRIMARY KEY,
        report_type VARCHAR(30) NOT NULL,
        title VARCHAR(250) NOT NULL,
        region_id VARCHAR(10),
        period_start DATE,
        period_end DATE,
        content JSONB NOT NULL,
        created_by VARCHAR(80),
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )""",
    "CREATE INDEX IF NOT EXISTS ix_fo_archive_lookup ON fo_report_archive (report_type, region_id, created_at DESC)",
    """CREATE TABLE IF NOT EXISTS fo_model_jobs (
        id SERIAL PRIMARY KEY,
        model_name VARCHAR(30) NOT NULL,
        status VARCHAR(12) NOT NULL DEFAULT 'running',
        started_by VARCHAR(80),
        log_tail TEXT,
        started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        finished_at TIMESTAMPTZ
    )""",
    # ---- v5 : agent accounts and structured field reports (idempotent migrations) ----
    "ALTER TABLE fo_agents ADD COLUMN IF NOT EXISTS user_id INTEGER",
    "ALTER TABLE fo_agents ADD COLUMN IF NOT EXISTS status VARCHAR(12) NOT NULL DEFAULT 'approved'",
    "ALTER TABLE fo_agents ADD COLUMN IF NOT EXISTS origin VARCHAR(10) NOT NULL DEFAULT 'admin'",
    "ALTER TABLE fo_agents ADD COLUMN IF NOT EXISTS facility VARCHAR(120)",
    "ALTER TABLE fo_agents ADD COLUMN IF NOT EXISTS district VARCHAR(80)",
    "ALTER TABLE fo_agents ADD COLUMN IF NOT EXISTS commune VARCHAR(80)",
    "CREATE UNIQUE INDEX IF NOT EXISTS ux_fo_agents_user ON fo_agents (user_id) WHERE user_id IS NOT NULL",
    "ALTER TABLE fo_field_reports ADD COLUMN IF NOT EXISTS report_type VARCHAR(12) NOT NULL DEFAULT 'weekly'",
    "ALTER TABLE fo_field_reports ADD COLUMN IF NOT EXISTS district VARCHAR(80)",
    "ALTER TABLE fo_field_reports ADD COLUMN IF NOT EXISTS commune VARCHAR(80)",
    "ALTER TABLE fo_field_reports ADD COLUMN IF NOT EXISTS village VARCHAR(120)",
    "ALTER TABLE fo_field_reports ADD COLUMN IF NOT EXISTS facility VARCHAR(120)",
    "ALTER TABLE fo_field_reports ADD COLUMN IF NOT EXISTS tests_rdt INTEGER",
    "ALTER TABLE fo_field_reports ADD COLUMN IF NOT EXISTS tests_microscopy INTEGER",
    "ALTER TABLE fo_field_reports ADD COLUMN IF NOT EXISTS positive_rdt INTEGER",
    "ALTER TABLE fo_field_reports ADD COLUMN IF NOT EXISTS positive_microscopy INTEGER",
    "ALTER TABLE fo_field_reports ADD COLUMN IF NOT EXISTS clinical_cases INTEGER",
    "ALTER TABLE fo_field_reports ADD COLUMN IF NOT EXISTS severe_cases INTEGER",
    "ALTER TABLE fo_field_reports ADD COLUMN IF NOT EXISTS referrals INTEGER",
    "ALTER TABLE fo_field_reports ADD COLUMN IF NOT EXISTS pregnant_cases INTEGER",
    "ALTER TABLE fo_field_reports ADD COLUMN IF NOT EXISTS act_treated INTEGER",
    "ALTER TABLE fo_field_reports ADD COLUMN IF NOT EXISTS cases_by_age_sex JSONB",
    "ALTER TABLE fo_field_reports ADD COLUMN IF NOT EXISTS screened_muac INTEGER",
    "ALTER TABLE fo_field_reports ADD COLUMN IF NOT EXISTS sam_cases INTEGER",
    "ALTER TABLE fo_field_reports ADD COLUMN IF NOT EXISTS mam_cases INTEGER",
    "ALTER TABLE fo_field_reports ADD COLUMN IF NOT EXISTS oedema_cases INTEGER",
    "ALTER TABLE fo_field_reports ADD COLUMN IF NOT EXISTS nutrition_referrals INTEGER",
    "ALTER TABLE fo_field_reports ADD COLUMN IF NOT EXISTS stockouts JSONB NOT NULL DEFAULT '[]'::jsonb",
    "ALTER TABLE fo_field_reports ADD COLUMN IF NOT EXISTS event_summary TEXT",
    "ALTER TABLE fo_field_reports ADD COLUMN IF NOT EXISTS submitted_by VARCHAR(80)",
    """CREATE TABLE IF NOT EXISTS fo_report_cases (
        id SERIAL PRIMARY KEY,
        report_id INTEGER NOT NULL REFERENCES fo_field_reports(id) ON DELETE CASCADE,
        age_months INTEGER,
        sex VARCHAR(1) NOT NULL DEFAULT 'U',
        pregnant BOOLEAN,
        village VARCHAR(120),
        test_type VARCHAR(12) NOT NULL DEFAULT 'rdt',
        test_result VARCHAR(12) NOT NULL DEFAULT 'positive',
        species VARCHAR(12),
        severity VARCHAR(14) NOT NULL DEFAULT 'uncomplicated',
        treatment VARCHAR(16),
        outcome VARCHAR(12) NOT NULL DEFAULT 'unknown',
        onset_date DATE,
        notes VARCHAR(300)
    )""",
    "CREATE INDEX IF NOT EXISTS ix_fo_cases_report ON fo_report_cases (report_id)",
    # A dispatch may carry a recipe (v7): the agent can then read the full recipe in the portal.
    # English only: older databases kept a French copy next to the English one. The English text becomes the message,
    # then the French columns are dropped. On a new database the columns do not exist and this does nothing.
    """DO $$ BEGIN
        IF EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'fo_dispatches' AND column_name = 'message_en') THEN
            UPDATE fo_dispatches SET message = message_en WHERE message_en IS NOT NULL AND message_en <> '';
            ALTER TABLE fo_dispatches DROP COLUMN message_en;
        END IF;
        IF EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'fo_recipes' AND column_name = 'content_fr') THEN
            ALTER TABLE fo_recipes DROP COLUMN content_fr;
        END IF;
    END $$""",
    "ALTER TABLE fo_dispatches ADD COLUMN IF NOT EXISTS recipe_id INTEGER REFERENCES fo_recipes(id) ON DELETE SET NULL",
    "CREATE INDEX IF NOT EXISTS ix_fo_dispatches_recipe ON fo_dispatches (recipe_id)",
]

_schema_lock = asyncio.Lock()
_schema_ready = False


async def ensure_schema() -> None:
    """Create the field tables if they do not exist (idempotent)."""
    global _schema_ready
    if _schema_ready:
        return
    async with _schema_lock:
        if _schema_ready:
            return
        from src.database import engine

        async with engine.begin() as conn:
            for statement in DDL:
                await conn.execute(text(statement))
        _schema_ready = True


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    await ensure_schema()
    from src.database import AsyncSessionLocal

    async with AsyncSessionLocal() as session:
        yield session


def as_json(value: Any) -> Any:
    """Normalise a JSONB value that may come back as str or as Python data."""
    if isinstance(value, (str, bytes)):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def row_to_dict(row: Any) -> dict[str, Any]:
    data = dict(row._mapping)
    for key, val in list(data.items()):
        if hasattr(val, "isoformat"):
            data[key] = val.isoformat()
        elif val.__class__.__name__ == "Decimal":
            data[key] = float(val)
    return data
