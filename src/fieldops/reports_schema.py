"""Structured field report (web form): validation schema and conversion to the ingestion pipeline.

A weekly report carries aggregated malaria counts (tests by type, confirmed cases, age and sex),
severe cases, referrals, malnutrition screening (MUAC), stock-outs and an optional line list of
individual cases. Individual cases never carry a name or a direct identifier.
An event notification reports an unusual situation (cluster of cases, deaths, stock-out) and is
always routed to coordinator review.
"""
from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from .inbound import ParsedReport

STOCKOUT_CODES = ("rdt", "act", "artesunate_iv", "paracetamol", "rutf", "rusf", "vitamin_a", "bednets", "gloves", "other")
MAX_CASES = 200


def _n() -> Any:
    return Field(default=None, ge=0, le=100_000)


class CaseIn(BaseModel):
    age_months: int | None = Field(default=None, ge=0, le=1500)
    sex: Literal["M", "F", "U"] = "U"
    pregnant: bool | None = None
    village: str | None = Field(default=None, max_length=120)
    test_type: Literal["rdt", "microscopy", "none"] = "rdt"
    test_result: Literal["positive", "negative", "not_done"] = "positive"
    species: Literal["falciparum", "vivax", "mixed", "other", "unknown"] | None = None
    severity: Literal["uncomplicated", "severe"] = "uncomplicated"
    treatment: Literal["act", "artesunate_iv", "none", "other"] | None = None
    outcome: Literal["recovering", "referred", "died", "unknown"] = "unknown"
    onset_date: date | None = None
    notes: str | None = Field(default=None, max_length=300)


class AgeSexCell(BaseModel):
    m: int = Field(default=0, ge=0, le=100_000)
    f: int = Field(default=0, ge=0, le=100_000)


class AgeSexIn(BaseModel):
    u5: AgeSexCell = AgeSexCell()
    age5_14: AgeSexCell = AgeSexCell()
    age15p: AgeSexCell = AgeSexCell()

    def total(self) -> int:
        return sum(c.m + c.f for c in (self.u5, self.age5_14, self.age15p))


class ReportIn(BaseModel):
    region_id: str
    agent_id: int | None = None
    report_type: Literal["weekly", "event"] = "weekly"
    report_date: date | None = None
    district: str | None = Field(default=None, max_length=80)
    commune: str | None = Field(default=None, max_length=80)
    village: str | None = Field(default=None, max_length=120)
    facility: str | None = Field(default=None, max_length=120)
    # malaria: simple mode (totals) or detailed mode (by test type)
    cases_confirmed: int | None = _n()
    tests_done: int | None = _n()
    tests_rdt: int | None = _n()
    tests_microscopy: int | None = _n()
    positive_rdt: int | None = _n()
    positive_microscopy: int | None = _n()
    clinical_cases: int | None = _n()
    severe_cases: int | None = _n()
    deaths: int = Field(default=0, ge=0, le=100_000)
    referrals: int | None = _n()
    pregnant_cases: int | None = _n()
    act_treated: int | None = _n()
    cases_by_age_sex: AgeSexIn | None = None
    # nutrition screening
    screened_muac: int | None = _n()
    sam_cases: int | None = _n()
    mam_cases: int | None = _n()
    oedema_cases: int | None = _n()
    nutrition_referrals: int | None = _n()
    # context
    stockouts: list[str] = Field(default_factory=list)
    event_summary: str | None = Field(default=None, max_length=2000)
    notes: str | None = Field(default=None, max_length=4000)
    cases: list[CaseIn] = Field(default_factory=list)

    @field_validator("stockouts")
    @classmethod
    def _stockouts(cls, value: list[str]) -> list[str]:
        unknown = [v for v in value if v not in STOCKOUT_CODES]
        if unknown:
            raise ValueError(f"Unknown stock-out item: {unknown[0]}")
        return sorted(set(value))

    @field_validator("cases")
    @classmethod
    def _cases(cls, value: list[CaseIn]) -> list[CaseIn]:
        if len(value) > MAX_CASES:
            raise ValueError(f"At most {MAX_CASES} individual cases per report")
        return value

    @field_validator("district", "commune", "village", "facility", "event_summary", "notes")
    @classmethod
    def _strip(cls, value: str | None) -> str | None:
        value = value.strip() if value else None
        return value or None

    def resolved_totals(self) -> tuple[int | None, int | None]:
        """(confirmed cases, tests performed): detail by test type wins over the simple totals."""
        tests = self.tests_done
        if self.tests_rdt is not None or self.tests_microscopy is not None:
            tests = (self.tests_rdt or 0) + (self.tests_microscopy or 0)
        cases = self.cases_confirmed
        if self.positive_rdt is not None or self.positive_microscopy is not None:
            cases = (self.positive_rdt or 0) + (self.positive_microscopy or 0)
        return cases, tests

    @model_validator(mode="after")
    def _weekly_needs_totals(self) -> "ReportIn":
        cases, tests = self.resolved_totals()
        if self.report_type == "weekly" and (cases is None or tests is None):
            raise ValueError("Tests performed and confirmed cases are required for a weekly report")
        return self


DETAIL_FIELDS = (
    "report_type", "district", "commune", "village", "facility", "tests_rdt", "tests_microscopy",
    "positive_rdt", "positive_microscopy", "clinical_cases", "severe_cases", "referrals", "pregnant_cases",
    "act_treated", "screened_muac", "sam_cases", "mam_cases", "oedema_cases", "nutrition_referrals", "event_summary",
)


def to_parsed(body: ReportIn) -> ParsedReport:
    cases, tests = body.resolved_totals()
    detail: dict[str, Any] = {name: getattr(body, name) for name in DETAIL_FIELDS}
    detail["cases_by_age_sex"] = body.cases_by_age_sex.model_dump() if body.cases_by_age_sex else None
    detail["stockouts"] = list(body.stockouts)
    rows = [c.model_dump() for c in body.cases]
    return ParsedReport(body.region_id, cases or 0, tests or 0, body.deaths, body.notes, detail, rows)
