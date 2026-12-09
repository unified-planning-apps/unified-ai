"""Report center: content builders and CSV / PDF renderers."""
from __future__ import annotations

import csv
import io
from datetime import date, datetime, timezone
from typing import Any
from xml.sax.saxutils import escape

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from .config import LEVEL_LABEL, MODEL_DATA_NOTICE
from .predictions import latest_snapshots
from .regions import load_regions, region_name
from .stocks import region_stock

REPORT_TYPES = {
    "malaria_weekly": "Malaria weekly report",
    "nutrition_summary": "Nutrition summary",
    "situation_combined": "Combined situation report",
    "field_reports": "Field reports extract",
}


def _rc(column: str, region_id: str | None) -> str:
    return f"AND {column} = :r" if region_id else ""


def _p(start: date, end: date, region_id: str | None) -> dict[str, Any]:
    params: dict[str, Any] = {"s": start, "e": end}
    if region_id:
        params["r"] = region_id
    return params


def _table(columns: list[str], rows: list[list[Any]]) -> dict[str, Any]:
    return {"columns": columns, "rows": [["" if c is None else c for c in r] for r in rows]}


def _pct(value: float | None) -> str:
    return "" if value is None else f"{value * 100:.0f}%"


async def _risk_section(snaps: dict[str, Any], region_id: str | None) -> dict[str, Any]:
    rows = []
    for region in load_regions():
        if region_id and region["id"] != region_id:
            continue
        m = snaps.get(region["id"], {}).get("malaria", {})
        level = m.get("level")
        rows.append([region["name"], LEVEL_LABEL.get(level, "No model coverage" if m else "Not computed"), _pct(m.get("score"))])
    return {"heading": "Malaria risk overview", "table": _table(["Region", "Risk level", "Risk score"], rows)}


async def _nutrition_section(snaps: dict[str, Any], region_id: str | None) -> dict[str, Any]:
    rows = []
    for region in load_regions():
        if region_id and region["id"] != region_id:
            continue
        n = snaps.get(region["id"], {}).get("nutrition", {})
        payload = n.get("payload") or {}
        rows.append(
            [
                region["name"],
                LEVEL_LABEL.get(n.get("level"), "Not computed"),
                "" if n.get("value") is None else f"{n['value']:.1f}",
                "" if payload.get("sam_pct") is None else f"{float(payload['sam_pct']):.1f}",
            ]
        )
    return {
        "heading": "Acute malnutrition outlook (14 days)",
        "table": _table(["Region", "Level", "Predicted GAM (%)", "Predicted SAM (%)"], rows),
    }


async def _field_section(db: AsyncSession, region_id: str | None, start: date, end: date) -> dict[str, Any]:
    rows = (
        await db.execute(
            text(
                f"""SELECT region_id,
                          COUNT(*) FILTER (WHERE filter_status = 'accepted') AS accepted,
                          COUNT(*) FILTER (WHERE filter_status = 'flagged') AS flagged,
                          COUNT(*) FILTER (WHERE filter_status = 'rejected') AS rejected,
                          COALESCE(SUM(cases_confirmed) FILTER (WHERE filter_status = 'accepted'), 0) AS cases,
                          COALESCE(SUM(tests_done) FILTER (WHERE filter_status = 'accepted'), 0) AS tests,
                          COALESCE(SUM(deaths) FILTER (WHERE filter_status = 'accepted'), 0) AS deaths
                   FROM fo_field_reports
                   WHERE report_date BETWEEN :s AND :e {_rc('region_id', region_id)}
                   GROUP BY region_id ORDER BY region_id"""
            ),
            _p(start, end, region_id),
        )
    ).all()
    table_rows = []
    for row in rows:
        positivity = f"{100 * row.cases / row.tests:.1f}%" if row.tests else ""
        table_rows.append([region_name(row.region_id), row.accepted, row.flagged, row.rejected, row.cases, row.tests, row.deaths, positivity])
    return {
        "heading": "Field reports received",
        "table": _table(["Region", "Accepted", "Flagged", "Rejected", "Cases", "Tests", "Deaths", "Positivity"], table_rows),
    }


async def _alerts_section(db: AsyncSession, region_id: str | None, start: date, end: date) -> dict[str, Any]:
    rows = (
        await db.execute(
            text(
                f"""SELECT d.created_at, d.region_id, d.kind, d.level, d.sent_by,
                          COUNT(r.id) FILTER (WHERE r.status = 'queued') AS ok, COUNT(r.id) AS total
                   FROM fo_dispatches d LEFT JOIN fo_dispatch_recipients r ON r.dispatch_id = d.id
                   WHERE d.created_at::date BETWEEN :s AND :e {_rc('d.region_id', region_id)}
                   GROUP BY d.id ORDER BY d.created_at DESC"""
            ),
            _p(start, end, region_id),
        )
    ).all()
    table_rows = [
        [row.created_at.strftime("%Y-%m-%d %H:%M"), region_name(row.region_id), row.kind or "", row.level or "", row.sent_by or "", f"{row.ok}/{row.total}"]
        for row in rows
    ]
    return {
        "heading": "Alerts dispatched to field agents",
        "table": _table(["Date", "Region", "Type", "Level", "Sent by", "Delivered/Recipients"], table_rows),
    }


async def _recipes_section(db: AsyncSession, region_id: str | None, start: date, end: date) -> dict[str, Any]:
    rows = (
        await db.execute(
            text(
                f"""SELECT r.created_at, r.region_id, r.name, r.target_population, r.source, a.full_name AS agent
                   FROM fo_recipes r LEFT JOIN fo_agents a ON a.id = r.agent_id
                   WHERE r.created_at::date BETWEEN :s AND :e {_rc('r.region_id', region_id)}
                   ORDER BY r.created_at DESC"""
            ),
            _p(start, end, region_id),
        )
    ).all()
    table_rows = [
        [row.created_at.strftime("%Y-%m-%d"), region_name(row.region_id), row.name, row.target_population or "", row.agent or "", row.source]
        for row in rows
    ]
    return {
        "heading": "Recipes generated",
        "table": _table(["Date", "Region", "Recipe", "Target", "Agent", "Source"], table_rows),
    }


async def _stock_section(db: AsyncSession, snaps: dict[str, Any], region_id: str | None) -> dict[str, Any]:
    rows = []
    for region in load_regions():
        if region_id and region["id"] != region_id:
            continue
        stock = await region_stock(db, region["id"], snaps.get(region["id"], {}).get("nutrition"))
        rows.append([region["name"], stock["sam_coverage_days"], stock["mam_coverage_days"], stock["sam_status"]])
    return {
        "heading": "Therapeutic food coverage (estimated days)",
        "table": _table(["Region", "SAM coverage (days)", "MAM coverage (days)", "Status"], rows),
    }


async def _field_extract(db: AsyncSession, region_id: str | None, start: date, end: date) -> dict[str, Any]:
    rows = (
        await db.execute(
            text(
                f"""SELECT f.report_date, f.region_id, a.full_name AS agent, f.source, f.cases_confirmed,
                          f.tests_done, f.deaths, f.filter_status, f.filter_reason
                   FROM fo_field_reports f LEFT JOIN fo_agents a ON a.id = f.agent_id
                   WHERE f.report_date BETWEEN :s AND :e {_rc('f.region_id', region_id)}
                   ORDER BY f.report_date DESC, f.id DESC"""
            ),
            _p(start, end, region_id),
        )
    ).all()
    table_rows = [
        [str(r.report_date), region_name(r.region_id), r.agent or "", r.source, r.cases_confirmed, r.tests_done, r.deaths, r.filter_status, r.filter_reason or ""]
        for r in rows
    ]
    return {
        "heading": "Field reports",
        "table": _table(["Date", "Region", "Agent", "Source", "Cases", "Tests", "Deaths", "Filter", "Reason"], table_rows),
    }


async def build_report(
    db: AsyncSession, report_type: str, region_id: str | None, start: date, end: date
) -> dict[str, Any]:
    snaps = await latest_snapshots(db)
    scope = region_name(region_id) if region_id else "National"
    sections: list[dict[str, Any]] = []
    if report_type == "malaria_weekly":
        sections = [
            await _risk_section(snaps, region_id),
            await _field_section(db, region_id, start, end),
            await _alerts_section(db, region_id, start, end),
        ]
    elif report_type == "nutrition_summary":
        sections = [
            await _nutrition_section(snaps, region_id),
            await _stock_section(db, snaps, region_id),
            await _recipes_section(db, region_id, start, end),
        ]
    elif report_type == "situation_combined":
        sections = [
            await _risk_section(snaps, region_id),
            await _nutrition_section(snaps, region_id),
            await _field_section(db, region_id, start, end),
            await _alerts_section(db, region_id, start, end),
            await _recipes_section(db, region_id, start, end),
        ]
    elif report_type == "field_reports":
        sections = [await _field_extract(db, region_id, start, end)]
    else:
        raise ValueError(f"Unknown report type '{report_type}'")
    return {
        "title": f"{REPORT_TYPES[report_type]} - {scope} - {start} to {end}",
        "report_type": report_type,
        "scope": scope,
        "region_id": region_id,
        "period": {"start": str(start), "end": str(end)},
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_notice": MODEL_DATA_NOTICE,
        "sections": sections,
    }


def to_csv(content: dict[str, Any]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow([content["title"]])
    writer.writerow(["Generated at", content["generated_at"]])
    writer.writerow(["Note", content["model_notice"]])
    for section in content["sections"]:
        writer.writerow([])
        writer.writerow([section["heading"]])
        table = section["table"]
        writer.writerow(table["columns"])
        writer.writerows(table["rows"])
    return buffer.getvalue()


def to_pdf(content: dict[str, Any]) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    styles = getSampleStyleSheet()
    cell = styles["BodyText"].clone("cell", fontSize=7.5, leading=9)
    head = styles["BodyText"].clone("head", fontSize=7.5, leading=9, textColor=colors.white)
    out = io.BytesIO()
    doc = SimpleDocTemplate(out, pagesize=landscape(A4), leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm)
    story: list[Any] = [
        Paragraph(escape(content["title"]), styles["Title"]),
        Paragraph(f"Generated at {escape(content['generated_at'])}", styles["Normal"]),
        Spacer(1, 6),
        Paragraph(f"<i>{escape(content['model_notice'])}</i>", styles["Normal"]),
        Spacer(1, 12),
    ]
    for section in content["sections"]:
        story.append(Paragraph(escape(section["heading"]), styles["Heading2"]))
        table = section["table"]
        if not table["rows"]:
            story.append(Paragraph("No data for this period.", styles["Italic"]))
            story.append(Spacer(1, 10))
            continue
        data = [[Paragraph(escape(str(c)), head) for c in table["columns"]]]
        for row in table["rows"]:
            data.append([Paragraph(escape(str(c)), cell) for c in row])
        grid = Table(data, repeatRows=1)
        grid.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a5f")),
                    ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#b0b7c3")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f5f8")]),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        story.append(grid)
        story.append(Spacer(1, 12))
    doc.build(story)
    return out.getvalue()
