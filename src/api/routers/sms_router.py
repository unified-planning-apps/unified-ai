"""
src/api/routers/sms.py
=======================
Endpoints SMS :
  POST /sms/envoyer-alertes     — Admin envoie alertes vers agents terrain
  POST /sms/rapport-entrant     — Webhook Africa's Talking (rapport terrain)
  GET  /sms/agents/{region_id}  — Liste des agents et leurs numéros
"""
from __future__ import annotations

import json
from datetime import date
from typing import List, Optional

from fastapi import APIRouter, Form, HTTPException, status
from loguru import logger
from pydantic import BaseModel

from src.services.sms_service import envoyer_alerte_sms, envoyer_rapport_sms

router = APIRouter(prefix="/sms", tags=["SMS"])

# ── Numéros agents par région (à remplacer par une table DB) ───────────────
# Format : { region_code: ["+261XXXXXXXXX", ...] }
AGENTS_PAR_REGION: dict[str, list[str]] = {
    "MDG-SOF":  ["+261387274557"],   # exemple — à remplir avec vrais numéros
    "MDG-ANA":  [],
    "MDG_AND":  [],
    # ... autres régions
}

# ── Schémas ────────────────────────────────────────────────────────────────
class EnvoyerAlertesRequest(BaseModel):
    region_code:    str
    region_name:    str
    niveau:         str   # VERT | JAUNE | ORANGE | ROUGE
    score_risque:   float
    recommandations: List[str]
    gam_pct:        Optional[float] = None
    telephones:     Optional[List[str]] = None  # override manuel

class RapportSMSEntrant(BaseModel):
    region_code:    str
    cas_confirmes:  int
    tests_realises: int
    deces:          int = 0

# ── Endpoints ──────────────────────────────────────────────────────────────
@router.post("/envoyer-alertes")
async def envoyer_alertes(req: EnvoyerAlertesRequest):
    """
    Admin → envoie alertes SMS aux agents de la région concernée.
    """
    if req.niveau not in ("ORANGE", "ROUGE", "NUTRITION"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Seules les alertes ORANGE, ROUGE et NUTRITION sont envoyées par SMS."
        )

    telephones = req.telephones or AGENTS_PAR_REGION.get(req.region_code, [])

    if not telephones:
        return {
            "status": "skipped",
            "reason": f"Aucun agent enregistré pour {req.region_code}",
        }

    result = await envoyer_alerte_sms(
        telephones     = telephones,
        niveau         = req.niveau,
        region_name    = req.region_name,
        score          = req.score_risque,
        recommandations= req.recommandations,
        gam_pct        = req.gam_pct,
    )
    return result


@router.post("/rapport-entrant")
async def recevoir_rapport_sms(
    from_: str = Form(alias="from"),
    text:  str = Form(),
):
    """
    Webhook Africa's Talking — reçoit les rapports SMS des agents terrain.
    Format attendu : MDG-SOF 45 120 2
    (CODE_REGION CAS_CONFIRMES TESTS_REALISES DECES)
    """
    logger.info("SMS entrant de {} : {}", from_, text)

    try:
        parts = text.strip().split()
        if len(parts) < 3:
            raise ValueError("Format invalide")

        region_code    = parts[0].upper()
        cas_confirmes  = int(parts[1])
        tests_realises = int(parts[2])
        deces          = int(parts[3]) if len(parts) > 3 else 0

    except (ValueError, IndexError):
        logger.warning("SMS mal formaté de {} : {}", from_, text)
        # Envoyer un message d'aide
        await envoyer_rapport_sms(
            telephone      = from_.strip(),
            region_code    = "?",
            cas_confirmes  = 0,
            tests_realises = 0,
        )
        return {"status": "format_error"}

    # Accusé de réception
    await envoyer_rapport_sms(
        telephone      = from_,
        region_code    = region_code,
        cas_confirmes  = cas_confirmes,
        tests_realises = tests_realises,
        deces          = deces,
    )

    logger.success(
        "Rapport terrain reçu — {} | cas={} tests={} décès={}",
        region_code, cas_confirmes, tests_realises, deces
    )

    return {
        "status":         "received",
        "region_code":    region_code,
        "cas_confirmes":  cas_confirmes,
        "tests_realises": tests_realises,
        "deces":          deces,
        "source":         "SMS_TERRAIN",
        "telephone":      from_.strip(),
        "date":           date.today().isoformat(),
    }


@router.get("/agents/{region_id}")
async def lister_agents(region_id: str):
    """Retourne les numéros des agents enregistrés pour une région."""
    telephones = AGENTS_PAR_REGION.get(region_id, [])
    return {
        "region_id":  region_id,
        "nb_agents":  len(telephones),
        "telephones": telephones,
    }
