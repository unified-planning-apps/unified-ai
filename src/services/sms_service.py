"""
src/services/sms_service.py
============================
Service SMS via MMS Duck API.
Documentation : https://mmsduck.com
"""
from __future__ import annotations

import httpx
from loguru import logger
from typing import List, Optional

from config.settings import settings

# ── Templates de messages ──────────────────────────────────────────────────
TEMPLATES = {
    "ROUGE": (
        "ALERTE CRITIQUE — {region}\n"
        "Risque paludisme ROUGE (score {score:.0%}).\n"
        "{reco}\n"
        "Action immediate requise. — HealthShield"
    ),
    "ORANGE": (
        "ALERTE — {region}\n"
        "Risque paludisme ORANGE (score {score:.0%}).\n"
        "{reco}\n"
        "Surveillance renforcee. — HealthShield"
    ),
    "JAUNE": (
        "SURVEILLANCE — {region}\n"
        "Risque paludisme JAUNE (score {score:.0%}).\n"
        "{reco}\n"
        "— HealthShield"
    ),
    "NUTRITION": (
        "ALERTE NUTRITION — {region}\n"
        "GAM prevu : {gam:.1f}% (seuil OMS : 10%).\n"
        "{reco}\n"
        "— HealthShield"
    ),
}

def _build_message(
    niveau: str,
    region_name: str,
    score: float,
    recommandations: List[str],
    gam_pct: Optional[float] = None,
) -> str:
    reco = recommandations[0] if recommandations else ""
    if len(reco) > 80:
        reco = reco[:77] + "..."

    if niveau == "NUTRITION" and gam_pct:
        msg = TEMPLATES["NUTRITION"].format(
            region=region_name, gam=gam_pct, reco=reco
        )
    else:
        template = TEMPLATES.get(niveau, TEMPLATES["JAUNE"])
        msg = template.format(region=region_name, score=score, reco=reco)
    return msg[:480]


async def _envoyer_sms(telephone: str, message: str) -> dict:
    """Appel HTTP vers l'API MMS Duck."""
    if not settings.mmsduck_api_key:
        logger.warning("MMSDUCK_API_KEY non configurée — SMS non envoyé")
        return {"status": "skipped", "reason": "no_api_key"}

    # Normaliser le numéro — supprimer les espaces
    telephone = telephone.strip().replace(" ", "")

    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.post(
            "https://api.mmsduck.com/api/v1/sms/send",
            headers={
                "Authorization": f"Bearer {settings.mmsduck_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "to": telephone,
                "message": message,
            },
        )
        if not response.is_success:
            logger.error("MMS Duck erreur {} : {}", response.status_code, response.text)
            response.raise_for_status()
        return response.json()

async def envoyer_alerte_sms(
    telephones: List[str],
    niveau: str,
    region_name: str,
    score: float,
    recommandations: List[str],
    gam_pct: Optional[float] = None,
) -> dict:
    """Envoie une alerte SMS à une liste de numéros."""
    if not telephones:
        return {"status": "skipped", "reason": "no_recipients"}

    message = _build_message(niveau, region_name, score, recommandations, gam_pct)
    resultats = []

    for telephone in telephones:
        try:
            result = await _envoyer_sms(telephone, message)
            logger.success(
                "SMS envoyé — {} | {} | niveau {}",
                region_name, telephone, niveau
            )
            resultats.append({"telephone": telephone, "status": "sent", "response": result})
        except Exception as exc:
            logger.error("Erreur SMS {} : {}", telephone, exc)
            resultats.append({"telephone": telephone, "status": "error", "error": str(exc)})

    return {
        "status": "done",
        "message": message,
        "resultats": resultats,
    }


async def envoyer_rapport_sms(
    telephone: str,
    region_code: str,
    cas_confirmes: int,
    tests_realises: int,
    deces: int = 0,
) -> dict:
    """Accusé de réception après rapport terrain."""
    message = (
        f"Rapport recu — {region_code}\n"
        f"Cas: {cas_confirmes} | Tests: {tests_realises} | Deces: {deces}\n"
        f"Merci. — HealthShield"
    )
    try:
        result = await _envoyer_sms(telephone.strip(), message)
        return {"status": "sent", "response": result}
    except Exception as exc:
        logger.error("Erreur accuse reception SMS : {}", exc)
        return {"status": "error", "error": str(exc)}
