"""Shared constants and small pure helpers (levels, thresholds, assumptions)."""
from __future__ import annotations

LEVELS = ("VERT", "JAUNE", "ORANGE", "ROUGE")
LEVEL_RANK = {name: idx for idx, name in enumerate(LEVELS)}
LEVEL_LABEL = {"VERT": "Low", "JAUNE": "Moderate", "ORANGE": "High", "ROUGE": "Very high"}
LEVEL_COLOR = {
    "VERT": "#2E7D32",
    "JAUNE": "#F9A825",
    "ORANGE": "#EF6C00",
    "ROUGE": "#C62828",
}
ALERT_LEVELS = ("ORANGE", "ROUGE")

# Data provenance notice attached to every generated report and shown in the
# model administration page. Keep aligned with the statement sent to the
# evaluation panel.
MODEL_DATA_NOTICE = (
    "Predictive models are currently trained on synthetic data calibrated on "
    "published epidemiological profiles. Outputs are decision-support "
    "indicators and have not been validated against DHIS2 case reports."
)

# Planning assumptions used for stock coverage estimates (documented in the UI).
UNDER5_SHARE = 0.17
RUTF_SACHETS_PER_CHILD_PER_DAY = 2.0
RUSF_SACHETS_PER_CHILD_PER_DAY = 1.0

STOCK_ITEMS = [
    {"code": "RUTF", "label": "RUTF", "unit": "sachets"},
    {"code": "RUSF", "label": "RUSF", "unit": "sachets"},
    {"code": "PLUMPY_NUT", "label": "Plumpy'Nut", "unit": "sachets"},
    {"code": "SPIRULINA", "label": "Spirulina", "unit": "kg"},
    {"code": "IODIZED_SALT", "label": "Iodized salt", "unit": "kg"},
    {"code": "IRON_FOLATE", "label": "Iron-folate", "unit": "tablets"},
    {"code": "VITAMIN_A", "label": "Vitamin A", "unit": "capsules"},
    {"code": "ZINC", "label": "Zinc", "unit": "tablets"},
]

FOOD_PROFILES = {
    "MDG-ANA": ["rice", "cassava", "potato", "green leaves"],
    "MDG_AND": ["cassava", "maize", "beans", "sweet potato"],
    "MDG-ASO": ["maize", "cassava", "sweet potato", "fish"],
    "MDG-ATS": ["rice", "breadfruit", "fish", "banana"],
    "MDG-BOE": ["rice", "fish", "sweet potato", "peanuts"],
    "MDG-SOF": ["rice", "cassava", "fish", "peanuts"],
    "MDG-DIA": ["rice", "breadfruit", "fish", "coconut"],
    "MDG-SAV": ["rice", "banana", "fish", "beans"],
}
DEFAULT_FOODS = ["rice", "cassava", "beans", "local green leaves"]


def nutrition_level(gam_pct: float | None) -> str | None:
    """WHO-style classification of predicted global acute malnutrition (GAM)."""
    if gam_pct is None:
        return None
    if gam_pct >= 15.0:
        return "ROUGE"
    if gam_pct >= 10.0:
        return "ORANGE"
    if gam_pct >= 5.0:
        return "JAUNE"
    return "VERT"


def max_level(*levels: str | None) -> str | None:
    valid = [lv for lv in levels if lv in LEVEL_RANK]
    if not valid:
        return None
    return max(valid, key=lambda lv: LEVEL_RANK[lv])


def normalize_level(value: str | None) -> str | None:
    if not value:
        return None
    mapping = {
        "VERT": "VERT", "GREEN": "VERT", "LOW": "VERT",
        "JAUNE": "JAUNE", "YELLOW": "JAUNE", "MODERATE": "JAUNE",
        "ORANGE": "ORANGE", "HIGH": "ORANGE",
        "ROUGE": "ROUGE", "RED": "ROUGE", "VERY HIGH": "ROUGE",
    }
    return mapping.get(str(value).strip().upper())
