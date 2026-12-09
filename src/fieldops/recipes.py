"""Recipe and precaution generation (OpenAI) with persistence and SMS composition."""
from __future__ import annotations

import json
import re
from datetime import date
from typing import Any

from loguru import logger
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from .config import DEFAULT_FOODS, FOOD_PROFILES
from .db import dumps
from .sms import MAX_SMS_CHARS, ascii_fold

TARGET_LABEL_EN = {
    "children_6_23m": "Children 6 to 23 months",
    "children_2_5y": "Children 2 to 5 years",
    "pregnant_women": "Pregnant and breastfeeding women",
    "family": "Family",
}
TARGETS = TARGET_LABEL_EN
RECIPE_FIELDS = ("name", "ingredients", "preparation", "nutritional_value")


def _clean_version(raw: Any) -> dict[str, Any] | None:
    """One language version of a recipe, or None when it has no name."""
    if not isinstance(raw, dict) or not str(raw.get("name") or "").strip():
        return None
    ingredients = raw.get("ingredients") if isinstance(raw.get("ingredients"), list) else []
    return {
        "name": str(raw["name"]).strip(),
        "ingredients": [i for i in ingredients if isinstance(i, dict)],
        "preparation": str(raw.get("preparation") or "").strip() or None,
        "nutritional_value": str(raw.get("nutritional_value") or "").strip() or None,
    }


def split_versions(item: Any) -> dict[str, Any] | None:
    """A generated recipe is a single English version (everything in the application is English)."""
    if isinstance(item, dict) and isinstance(item.get("en"), dict):  # tolerate the older two-language shape
        item = item["en"]
    return _clean_version(item)


def season_label(today: date | None = None) -> str:
    month = (today or date.today()).month
    if month in (12, 1, 2, 3):
        return "rainy and cyclone season, lean period"
    if month in (4, 5):
        return "end of rainy season, early harvest"
    if month in (6, 7, 8, 9):
        return "dry season"
    return "start of rainy season, lean period"


async def _openai_json(system: str, user: str, max_tokens: int, temperature: float) -> dict[str, Any]:
    from openai import AsyncOpenAI

    from config.settings import settings

    if not getattr(settings, "openai_api_key", ""):
        raise RuntimeError("OPENAI_API_KEY is not configured")
    client = AsyncOpenAI(api_key=settings.openai_api_key)
    response = await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=temperature,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)


def _fallback_recipes(foods: list[str], count: int) -> list[dict[str, Any]]:
    """Offline recipes (English), used when the language model is not available."""
    first, last = foods[0], foods[-1]
    base = [
        {
            "name": f"Enriched {first} and peanut porridge",
            "ingredients": [{"item": first, "quantity": "3 tablespoons"}, {"item": "peanut paste", "quantity": "1 tablespoon"}, {"item": "clean water", "quantity": "250 ml"}],
            "preparation": "1. Cook the flour or pulp in clean water for 15 minutes, stirring. 2. Add the peanut paste. 3. Let it cool a little before serving.",
            "nutritional_value": "Source of energy and plant protein.",
        },
        {
            "name": f"{last.capitalize()} and green leaves soup",
            "ingredients": [{"item": last, "quantity": "1 handful"}, {"item": "local green leaves", "quantity": "1 handful"}, {"item": "oil", "quantity": "1 teaspoon"}],
            "preparation": "1. Sauté briefly. 2. Cover with clean water and cook for 20 minutes. 3. Mash to a texture suited to the child.",
            "nutritional_value": "Provides iron and vitamins A and C.",
        },
    ]
    return base[:count]


async def generate_recipes(
    db: AsyncSession,
    region_id: str,
    region_name: str,
    target_key: str,
    count: int,
    gam_pct: float | None,
    agent_id: int | None,
    created_by: str,
    dispatch_id: int | None = None,
) -> list[dict[str, Any]]:
    foods = FOOD_PROFILES.get(region_id, DEFAULT_FOODS)
    target_en = TARGET_LABEL_EN.get(target_key, TARGET_LABEL_EN["children_6_23m"])
    recent = (
        await db.execute(
            text("SELECT name FROM fo_recipes WHERE region_id = :r ORDER BY created_at DESC LIMIT 10"),
            {"r": region_id},
        )
    ).all()
    avoid = [row.name for row in recent]
    system = "You are a humanitarian nutrition specialist working in Madagascar. Answer with a single JSON object."
    user = (
        f"Create {count} different home recipes for {target_en} in the region {region_name}.\n"
        f"Season: {season_label()}. Predicted acute malnutrition (GAM): "
        f"{'not available' if gam_pct is None else f'{gam_pct:.1f} percent'}.\n"
        f"Locally available foods: {', '.join(foods)}.\n"
        f"Do not repeat these recipe names: {', '.join(avoid) if avoid else 'none'}.\n"
        "Constraints: low cost, rural kitchen without special equipment, safe water and hygiene note.\n"
        "Preparation: numbered steps in one text, for example '1. Wash the rice. 2. Boil it for 20 minutes.'.\n"
        'JSON format: {"recipes":[{"name":"","ingredients":[{"item":"","quantity":""}],"preparation":"","nutritional_value":""}]}'
    )
    source = "openai"
    try:
        data = await _openai_json(system, user, max_tokens=2600, temperature=0.9)
        versions = [split_versions(r) for r in data.get("recipes", [])]
        versions = [v for v in versions if v][:count]
        if not versions:
            raise ValueError("empty recipe list")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Recipe generation fallback for {}: {}", region_id, exc)
        versions = [split_versions(r) for r in _fallback_recipes(foods, count)]
        source = "fallback"

    saved: list[dict[str, Any]] = []
    for en in versions:
        row = (
            await db.execute(
                text(
                    """INSERT INTO fo_recipes
                       (region_id, agent_id, dispatch_id, name, target_population, ingredients,
                        preparation, nutritional_value, source, context, created_by)
                       VALUES (:r, :a, :d, :n, :t, CAST(:i AS JSONB), :p, :v, :s, CAST(:c AS JSONB), :u)
                       RETURNING id, created_at"""
                ),
                {
                    "r": region_id,
                    "a": agent_id,
                    "d": dispatch_id,
                    "n": en["name"][:200],
                    "t": target_en[:160],
                    "i": dumps(en["ingredients"]),
                    "p": en["preparation"],
                    "v": en["nutritional_value"],
                    "s": source,
                    "c": dumps({"gam_pct": gam_pct, "season": season_label(), "foods": foods, "lang": "en"}),
                    "u": created_by,
                },
            )
        ).first()
        saved.append({"id": row.id, "name": en["name"], "source": source, "created_at": row.created_at.isoformat()})
    await db.commit()
    return saved


def _fallback_precautions(kind: str, level: str) -> list[str]:
    """Offline precautions (English), used when the language model is not available."""
    if kind == "malaria":
        en = ["Sleep under an insecticide-treated net every night", "Fever: do a rapid test (RDT) without waiting"]
    else:
        en = ["Screen children aged 6 to 59 months with the MUAC band", "Refer cases to the health centre for treatment"]
    if level == "ROUGE":
        en.append("Alert the district supervisor")
    return en


async def generate_precautions(kind: str, region_name: str, level: str) -> list[str]:
    """Two or three short, actionable precautions in English (they go into the SMS and are shown on the platform)."""
    system = "You write short field instructions for community health workers in Madagascar. Answer with JSON only."
    user = (
        f"Alert type: {kind}. Level: {level}. Region: {region_name}. Season: {season_label()}.\n"
        "Write 2 precautions in English, imperative form, each under 80 characters, no emojis.\n"
        'JSON format: {"precautions":["",""]}'
    )
    try:
        data = await _openai_json(system, user, max_tokens=300, temperature=0.6)
        en = [str(p).strip()[:90] for p in data.get("precautions", []) if str(p).strip()][:3]
        if en:
            return en
    except Exception as exc:  # noqa: BLE001
        logger.warning("Precaution generation fallback: {}", exc)
    return _fallback_precautions(kind, level)


LEVEL_LABEL_EN = {"VERT": "LOW", "JAUNE": "MODERATE", "ORANGE": "HIGH", "ROUGE": "VERY HIGH"}
KIND_EN = {"malaria": "MALARIA", "nutrition": "MALNUTRITION"}


def compose_sms(
    level: str,
    kind: str,
    region_name: str,
    precautions: list[str],
    recipe_name: str | None = None,
    reply_hint: str | None = None,
) -> str:
    """The alert SMS, in English. Sent and stored as it is written here."""
    head = f"HEALTHSHIELD ALERT {LEVEL_LABEL_EN.get(level, level)} {KIND_EN.get(kind, kind.upper())} - {region_name}."
    pieces: list[list[str]] = [[head], precautions[:1], precautions[1:2]]
    optional = [[f"Recipe: {recipe_name}."] if recipe_name else [], [reply_hint] if reply_hint else []]
    sequence = [p for group in pieces + optional for p in group]
    message = ascii_fold(" ".join(sequence))
    # Drop trailing elements until the message fits in two SMS segments.
    while len(message) > MAX_SMS_CHARS and len(sequence) > 1:
        sequence.pop()
        message = ascii_fold(" ".join(sequence))
    return message[:MAX_SMS_CHARS]


# ----------------------------------------------------------------- a recipe as one SMS
RECIPE_SMS_CHARS = 306  # two concatenated segments of 153 characters: a recipe costs at most two SMS


def sms_segments(message: str) -> int:
    """Number of SMS segments (160 characters, then 153 per segment once concatenated)."""
    n = len(message)
    return 0 if n == 0 else 1 if n <= 160 else -(-n // 153)


def _ingredient_text(item: Any) -> str:
    if isinstance(item, str):
        return item.strip()
    if isinstance(item, dict):
        return " ".join(str(x).strip() for x in (item.get("item"), item.get("quantity")) if x).strip()
    return ""


_NUMBERED_STEP = re.compile(r"(?:^|\s)\d{1,2}[.)]\s+")


def split_steps(text: str | None) -> list[str]:
    """Steps of a preparation. "1. Peel. 2. Boil." gives two steps without their numbers; plain text is cut at the end
    of each sentence (not inside "1.5 kg"). Every step ends with a full stop."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return []
    padded = " " + clean
    if len(_NUMBERED_STEP.findall(padded)) >= 2:
        parts = _NUMBERED_STEP.split(padded)
    else:
        parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ])", clean)
    steps = [p.strip(" -\u2022") for p in parts]
    return [s if s[-1] in ".!?" else s + "." for s in steps if re.search(r"[A-Za-zÀ-ÿ]", s)]


def compose_recipe_sms(recipe: dict[str, Any]) -> str:
    """The recipe as one SMS of at most RECIPE_SMS_CHARS (two segments) characters, without accents.
    The message is in English.

    The name and the ingredients always stay. The nutritional note goes first, then the preparation is
    shortened sentence by sentence, so that what remains is still usable by a field agent.
    """
    name = (recipe.get("name") or "Recipe").strip()
    head = f"HEALTHSHIELD RECIPE: {name}."
    items = [t for t in (_ingredient_text(i) for i in recipe.get("ingredients") or []) if t]
    ingredients = f"Ingr: {', '.join(items)}." if items else ""
    steps = split_steps(recipe.get("preparation"))
    nutrition = (recipe.get("nutritional_value") or "").strip()

    options: list[list[str]] = []
    for count in range(len(steps), -1, -1):
        for with_nutrition in ((True, False) if count == len(steps) and nutrition else (False,)):
            options.append([head, ingredients, *steps[:count], *([nutrition] if with_nutrition else [])])
    for parts in options:
        message = ascii_fold(" ".join(p for p in parts if p))
        if len(message) <= RECIPE_SMS_CHARS:
            return message
    # Even the name and the ingredients are too long: keep as many ingredients as fit.
    kept: list[str] = []
    for item in items:
        trial = ascii_fold(f"{head} Ingr: {', '.join([*kept, item])}.")
        if len(trial) > RECIPE_SMS_CHARS:
            break
        kept.append(item)
    return ascii_fold(f"{head} Ingr: {', '.join(kept)}." if kept else head)[:RECIPE_SMS_CHARS]
