"""Field report ingestion: parsing, automatic filtering and persistence.

A report reaches the platform either as an SMS (webhook or simulator) or
through the web form. Both paths use the same pipeline:

    parse -> identify sender -> validate -> classify -> store -> sync

Classification outcomes
    accepted : consistent report from a registered agent; feeds the platform
    flagged  : plausible but needs human review; stored, not synchronised
    rejected : unusable (unknown sender/region, inconsistent numbers, ...)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from loguru import logger
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from .db import dumps
from .phone import normalize_phone
from .regions import region_aliases, region_index, short_code

KEYWORDS = {"RAPPORT", "RPT", "REPORT", "RAP"}
MAX_REASONABLE = 100_000
HELP_TEXT = "Format: CODE_REGION CAS TESTS DECES (ex: {example} 45 120 2)"


@dataclass
class ParsedReport:
    region_id: str
    cases: int
    tests: int
    deaths: int
    notes: str | None
    detail: dict[str, Any] = field(default_factory=dict)
    case_rows: list[dict[str, Any]] = field(default_factory=list)


class ParseError(ValueError):
    pass


def parse_report_text(raw: str) -> ParsedReport:
    tokens = [t for t in re.split(r"[\s,;/]+", (raw or "").strip()) if t]
    if tokens and tokens[0].upper() in KEYWORDS:
        tokens = tokens[1:]
    if len(tokens) < 3:
        raise ParseError("Message too short: expected region code and at least two numbers")
    aliases = region_aliases()
    region_id = aliases.get(tokens[0].upper())
    if region_id is None:
        raise ParseError(f"Unknown region code '{tokens[0]}'")
    numbers: list[int] = []
    rest = tokens[1:]
    idx = 0
    while idx < len(rest) and idx < 3 and re.fullmatch(r"\d+", rest[idx]):
        numbers.append(int(rest[idx]))
        idx += 1
    if len(numbers) < 2:
        raise ParseError("Expected at least cases and tests as integers")
    notes = " ".join(rest[idx:]) or None
    cases, tests = numbers[0], numbers[1]
    deaths = numbers[2] if len(numbers) > 2 else 0
    return ParsedReport(region_id, cases, tests, deaths, notes)


async def find_agent_by_phone(db: AsyncSession, phone: str | None) -> dict[str, Any] | None:
    if not phone:
        return None
    row = (
        await db.execute(
            text("SELECT id, full_name, phone, region_id, active FROM fo_agents WHERE phone = :p"),
            {"p": phone},
        )
    ).first()
    return dict(row._mapping) if row else None


def _iso(d: date) -> tuple[int, int]:
    iso = d.isocalendar()
    return iso[0], iso[1]


def _structural_error(parsed: ParsedReport) -> str | None:
    """Inconsistencies that make a detailed report unusable (rejected)."""
    d = parsed.detail or {}

    def g(key: str) -> int | None:
        return d.get(key)

    if d.get("report_type") == "event" and len((d.get("event_summary") or "").strip()) < 10:
        return "An event notification needs a description"
    for pos, tot, msg in (
        ("positive_rdt", "tests_rdt", "RDT positives exceed RDT tests performed"),
        ("positive_microscopy", "tests_microscopy", "Microscopy positives exceed microscopy tests performed"),
    ):
        if g(pos) is not None and g(tot) is not None and g(pos) > g(tot):
            return msg
    if g("severe_cases") is not None and g("severe_cases") > parsed.cases:
        return "Severe cases exceed confirmed cases"
    if g("pregnant_cases") is not None and g("pregnant_cases") > parsed.cases:
        return "Pregnant cases exceed confirmed cases"
    if g("screened_muac") is not None and (g("sam_cases") or 0) + (g("mam_cases") or 0) > g("screened_muac"):
        return "Malnutrition cases exceed children screened"
    return None


async def evaluate(
    db: AsyncSession,
    parsed: ParsedReport,
    agent: dict[str, Any] | None,
    source: str,
    report_date: date,
) -> tuple[str, str | None]:
    """Return (filter_status, reason)."""
    if region_index().get(parsed.region_id) is None:
        return "rejected", "Unknown region"
    if source == "SMS" and (agent is None):
        return "rejected", "Sender phone is not a registered agent"
    if agent is not None and not agent.get("active", True):
        return "rejected", "Agent account is inactive"
    if min(parsed.cases, parsed.tests, parsed.deaths) < 0:
        return "rejected", "Negative values are not allowed"
    if max(parsed.cases, parsed.tests, parsed.deaths) > MAX_REASONABLE:
        return "rejected", "Value exceeds the plausible range"
    detail = parsed.detail or {}
    is_event = detail.get("report_type") == "event"
    clinical = detail.get("clinical_cases") or 0
    if not is_event:  # an event notification carries rough figures: no test-based consistency checks
        if parsed.cases > parsed.tests:
            return "rejected", "Confirmed cases exceed tests performed"
        if parsed.deaths > parsed.cases + clinical:
            return "rejected", "Deaths exceed confirmed and clinical cases" if clinical else "Deaths exceed confirmed cases"
    problem = _structural_error(parsed)
    if problem:
        return "rejected", problem

    reasons: list[str] = []
    if agent is not None and agent.get("region_id") != parsed.region_id:
        reasons.append("Region differs from the agent assignment")

    if is_event:
        reasons.append("Event notification: requires coordinator review")
        return "flagged", "; ".join(reasons)

    year, week = _iso(report_date)
    dup_params: dict[str, Any] = {"r": parsed.region_id, "y": year, "w": week}
    agent_clause = ""
    if agent is not None:
        agent_clause = "AND agent_id = :a"
        dup_params["a"] = agent["id"]
    duplicate = (
        await db.execute(
            text(
                f"""SELECT id, cases_confirmed, tests_done, deaths FROM fo_field_reports
                   WHERE region_id = :r AND iso_year = :y AND iso_week = :w
                     AND filter_status = 'accepted' AND COALESCE(report_type, 'weekly') = 'weekly' {agent_clause}
                   ORDER BY created_at DESC LIMIT 1"""
            ),
            dup_params,
        )
    ).first()
    if duplicate is not None:
        same = (
            duplicate.cases_confirmed == parsed.cases
            and duplicate.tests_done == parsed.tests
            and duplicate.deaths == parsed.deaths
        )
        if same:
            return "rejected", "Duplicate of an accepted report for the same week"
        reasons.append("Another report exists for the same week with different values")

    history = (
        await db.execute(
            text(
                """SELECT AVG(cases_confirmed) AS avg_cases, COUNT(*) AS n FROM fo_field_reports
                   WHERE region_id = :r AND filter_status = 'accepted' AND COALESCE(report_type, 'weekly') = 'weekly'
                     AND created_at > NOW() - INTERVAL '28 days'"""
            ),
            {"r": parsed.region_id},
        )
    ).first()
    if history is not None and history.n and history.n >= 3 and history.avg_cases is not None:
        if parsed.cases > 3 * float(history.avg_cases) + 10:
            reasons.append("Cases are well above the recent regional average")
    if parsed.tests >= 20 and parsed.cases / parsed.tests > 0.6:
        reasons.append("Test positivity above 60 percent")

    breakdown = detail.get("cases_by_age_sex")
    if breakdown:
        total = sum(int((breakdown.get(group) or {}).get(sex, 0)) for group in ("u5", "age5_14", "age15p") for sex in ("m", "f"))
        if total != parsed.cases:
            reasons.append("Age and sex breakdown does not match confirmed cases")
    if sum(1 for c in parsed.case_rows if c.get("test_result") == "positive") > parsed.cases:
        reasons.append("More positive cases listed than confirmed cases")
    if detail.get("referrals") is not None and detail["referrals"] > parsed.cases + clinical:
        reasons.append("Referrals exceed reported cases")

    if reasons:
        return "flagged", "; ".join(reasons)
    return "accepted", None


JSON_COLUMNS = ("cases_by_age_sex", "stockouts")
DETAIL_COLUMNS = (
    "report_type", "district", "commune", "village", "facility", "tests_rdt", "tests_microscopy",
    "positive_rdt", "positive_microscopy", "clinical_cases", "severe_cases", "referrals", "pregnant_cases",
    "act_treated", "screened_muac", "sam_cases", "mam_cases", "oedema_cases", "nutrition_referrals", "event_summary",
)
CASE_COLUMNS = (
    "age_months", "sex", "pregnant", "village", "test_type", "test_result", "species", "severity",
    "treatment", "outcome", "onset_date", "notes",
)


async def store_report(
    db: AsyncSession,
    parsed: ParsedReport,
    agent: dict[str, Any] | None,
    source: str,
    phone: str | None,
    raw_text: str | None,
    report_date: date | None = None,
    submitted_by: str | None = None,
) -> dict[str, Any]:
    report_date = report_date or date.today()
    status, reason = await evaluate(db, parsed, agent, source, report_date)
    year, week = _iso(report_date)
    detail = dict(parsed.detail or {})
    detail.setdefault("report_type", "weekly")

    columns = ["agent_id", "region_id", "source", "sender_phone", "report_date", "iso_year", "iso_week",
               "cases_confirmed", "tests_done", "deaths", "notes", "raw_text", "filter_status", "filter_reason", "submitted_by"]
    values = [":agent", ":region", ":source", ":phone", ":rdate", ":y", ":w", ":cases", ":tests", ":deaths",
              ":notes", ":raw", ":status", ":reason", ":by"]
    params: dict[str, Any] = {
        "agent": agent["id"] if agent else None, "region": parsed.region_id, "source": source, "phone": phone,
        "rdate": report_date, "y": year, "w": week, "cases": parsed.cases, "tests": parsed.tests,
        "deaths": parsed.deaths, "notes": parsed.notes, "raw": raw_text, "status": status, "reason": reason,
        "by": submitted_by,
    }
    for column in DETAIL_COLUMNS:
        columns.append(column); values.append(f":d_{column}"); params[f"d_{column}"] = detail.get(column)
    breakdown = detail.get("cases_by_age_sex")
    columns.append("cases_by_age_sex"); values.append("CAST(:d_cases_by_age_sex AS JSONB)")
    params["d_cases_by_age_sex"] = dumps(breakdown) if breakdown is not None else None
    columns.append("stockouts"); values.append("CAST(:d_stockouts AS JSONB)")
    params["d_stockouts"] = dumps(detail.get("stockouts") or [])

    row = (
        await db.execute(
            text(f"INSERT INTO fo_field_reports ({', '.join(columns)}) VALUES ({', '.join(values)}) RETURNING id, created_at"),
            params,
        )
    ).first()
    for case in parsed.case_rows:
        await db.execute(
            text(
                f"INSERT INTO fo_report_cases (report_id, {', '.join(CASE_COLUMNS)}) "
                f"VALUES (:rid, {', '.join(':' + c for c in CASE_COLUMNS)})"
            ),
            {"rid": row.id, **{c: case.get(c) for c in CASE_COLUMNS}},
        )
    await db.commit()
    synced = False
    if status == "accepted" and detail["report_type"] == "weekly":
        synced = await sync_week_to_observations(db, parsed.region_id, year, week)
    return {
        "id": row.id,
        "filter_status": status,
        "filter_reason": reason,
        "region_id": parsed.region_id,
        "report_type": detail["report_type"],
        "cases_confirmed": parsed.cases,
        "tests_done": parsed.tests,
        "deaths": parsed.deaths,
        "synced_to_observations": synced,
    }


async def reject_unparsed(
    db: AsyncSession, phone: str | None, agent: dict[str, Any] | None, raw_text: str, reason: str
) -> dict[str, Any]:
    """Keep an audit trail of SMS that could not be parsed."""
    today = date.today()
    year, week = _iso(today)
    region = agent["region_id"] if agent else "UNKNOWN"
    row = (
        await db.execute(
            text(
                """INSERT INTO fo_field_reports
                   (agent_id, region_id, source, sender_phone, report_date, iso_year, iso_week,
                    raw_text, filter_status, filter_reason)
                   VALUES (:agent, :region, 'SMS', :phone, :rdate, :y, :w, :raw, 'rejected', :reason)
                   RETURNING id"""
            ),
            {
                "agent": agent["id"] if agent else None,
                "region": region,
                "phone": phone,
                "rdate": today,
                "y": year,
                "w": week,
                "raw": raw_text,
                "reason": reason,
            },
        )
    ).first()
    await db.commit()
    return {"id": row.id, "filter_status": "rejected", "filter_reason": reason, "region_id": region}


async def sync_week_to_observations(db: AsyncSession, region_id: str, year: int, week: int) -> bool:
    """Aggregate accepted reports of one region-week into malaria_observations.

    Best effort: the target table belongs to the existing schema. Any failure is
    rolled back with a savepoint and reported through the return value so that
    report ingestion itself is never blocked.
    """
    try:
        totals = (
            await db.execute(
                text(
                    """SELECT COALESCE(SUM(cases_confirmed),0) AS cases,
                              COALESCE(SUM(tests_done),0) AS tests,
                              COALESCE(SUM(deaths),0) AS deaths
                       FROM fo_field_reports
                       WHERE region_id = :r AND iso_year = :y AND iso_week = :w
                         AND filter_status = 'accepted' AND COALESCE(report_type, 'weekly') = 'weekly'"""
                ),
                {"r": region_id, "y": year, "w": week},
            )
        ).first()
        monday = date.fromisocalendar(year, week, 1)
        async with db.begin_nested():
            await db.execute(
                text(
                    """INSERT INTO malaria_observations
                       (region_code, semaine_iso, annee, date_debut_semaine,
                        cas_confirmes, tests_realises, deces, source, valide)
                       VALUES (:r, :w, :y, :d, :c, :t, :x, 'SMS_TERRAIN', TRUE)
                       ON CONFLICT (region_code, semaine_iso, annee, source, date_debut_semaine)
                       DO UPDATE SET cas_confirmes = EXCLUDED.cas_confirmes,
                                     tests_realises = EXCLUDED.tests_realises,
                                     deces = EXCLUDED.deces"""
                ),
                {
                    "r": region_id,
                    "w": week,
                    "y": year,
                    "d": monday,
                    "c": int(totals.cases),
                    "t": int(totals.tests),
                    "x": int(totals.deaths),
                },
            )
        await db.commit()
        return True
    except Exception as exc:  # noqa: BLE001 - target table is outside this module
        logger.warning("Observation sync skipped for {} {}-W{}: {}", region_id, year, week, exc)
        await db.rollback()
        return False


async def process_sms(db: AsyncSession, raw_phone: str | None, body: str) -> dict[str, Any]:
    """Full pipeline for one inbound SMS. Returns the decision and a reply text."""
    phone = normalize_phone(raw_phone)
    agent = await find_agent_by_phone(db, phone)
    try:
        parsed = parse_report_text(body)
    except ParseError as exc:
        example = short_code(agent["region_id"]) if agent else "SOF"
        result = await reject_unparsed(db, phone, agent, body, str(exc))
        result["reply"] = f"Rapport non valide. {HELP_TEXT.format(example=example)}"
        return result
    result = await store_report(db, parsed, agent, "SMS", phone, body)
    if result["filter_status"] == "accepted":
        result["reply"] = (
            f"Rapport recu {short_code(parsed.region_id)}: cas {parsed.cases}, "
            f"tests {parsed.tests}, deces {parsed.deaths}. Merci."
        )
    elif result["filter_status"] == "flagged":
        result["reply"] = "Rapport recu et transmis pour verification. Merci."
    else:
        result["reply"] = f"Rapport refuse: {result['filter_reason']}."
    return result
