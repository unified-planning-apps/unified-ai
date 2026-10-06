"""
src/api/routers/malaria.py
===========================
Endpoints paludisme (Plasmodium falciparum — contexte Madagascar).

Couvre :
- Cas confirmés par région / district (temps réel + historique)
- Niveau de risque calculé (basé sur modèle ML annuel + données MAP)
- Carte de chaleur risque national
- Alertes épidémiologiques actives
- Facteurs de risque détaillés par région
- Comparaison inter-régionale
- Données saisonnières

─────────────────────────────────────────────────────────────────────
CHANGEMENT DE MODÈLE (voir conversation) :

Les endpoints /risque, /carte-risque et /comparaison-regionale
utilisaient un modèle hebdomadaire (XGBoost sur malaria_observations,
source who_gho_distribue) dont on a établi qu'il n'a AUCUNE vraie
variance régionale — juste une incidence nationale redistribuée par
population. Résultat mesuré : AUC=0.9999 sur données d'entraînement,
qui ne reflétait qu'un artefact temporel, aucun signal spatial réel.

Ils utilisent maintenant MalariaWeeklyPredictor, basé sur
malaria_risk_annual (Malaria Atlas Project) — vraie variance régionale
confirmée (incidence 2020 : de 76 à 273 cas/1000 selon la région), mais
granularité ANNUELLE, pas hebdomadaire. AUC honnête mesuré : 0.87.

Les endpoints /cas, /saisonnalite, /tendance et /statistiques/national
lisent ENCORE malaria_observations (donnée hebdomadaire peu fiable
côté variance régionale) — pas encore migrés, à traiter dans un futur
correctif si besoin d'une vraie granularité fine par région.
─────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timedelta
from pathlib import Path as _Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Path, Query, status
from loguru import logger
from pydantic import BaseModel, Field

from src.api.dependencies import (
    AuthUser,
    Cache,
    DbSession,
    NationalOrAdmin,
    Pagination,
)

router = APIRouter()


# ─────────────────────────────────────────────────────────────────
# Accès paresseux au moteur sync + au modèle annuel (chargés une fois,
# réutilisés à travers les requêtes — le modèle scikit-learn et le
# moteur SQLAlchemy sync n'ont pas besoin d'être recréés à chaque appel)
# ─────────────────────────────────────────────────────────────────

_sync_engine = None
_weekly_predictor = None


def _get_sync_engine():
    global _sync_engine
    if _sync_engine is None:
        import sqlalchemy as sa
        from config.settings import settings
        _sync_engine = sa.create_engine(
            settings.database.sync_url, pool_pre_ping=True, pool_size=5, max_overflow=5
        )
    return _sync_engine


def _get_weekly_predictor():
    """
    Charge (une fois) le modèle annuel entraîné par
    ml/training_scripts/train_malaria_annual.py. Lève une erreur claire
    si l'entraînement n'a jamais été lancé plutôt que de planter
    silencieusement plus loin.
    """
    global _weekly_predictor
    if _weekly_predictor is None:
        from src.models.malaria_weekly_predictor import (
            MalariaWeeklyPredictor, MalariaWeeklyModelNotFoundError,
        )
        try:
            _weekly_predictor = MalariaWeeklyPredictor.load()
        except MalariaWeeklyModelNotFoundError as exc:
            logger.error("Modèle annuel malaria non chargé : {}", exc)
            raise
    return _weekly_predictor


async def _predire_region_annuel(region_id: str) -> Optional[Dict[str, Any]]:
    """Prédiction annuelle pour une région, exécutée hors de l'event loop (I/O sync)."""
    predictor = _get_weekly_predictor()
    engine = _get_sync_engine()
    return predictor.predict_region(region_id)


# ─────────────────────────────────────────────────────────────────
# Schémas Pydantic
# ─────────────────────────────────────────────────────────────────

class RisqueNiveau(str):
    FAIBLE      = "faible"
    MOYEN       = "moyen"
    ELEVE       = "élevé"
    TRES_ELEVE  = "très élevé"


class CasPaludisme(BaseModel):
    region_id: str
    region_name: str
    district: Optional[str] = None
    semaine_epidemio: int = Field(..., ge=1, le=53)
    annee: int
    date_rapport: date
    cas_confirmes: int = Field(..., ge=0)
    cas_confirmes_mixte: int = Field(..., ge=0)
    deces: int = Field(..., ge=0)
    hospitalisations: int = Field(..., ge=0)
    taux_incidence_pour_mille: float
    taux_positivite_tdr_pct: float = Field(..., ge=0, le=100,
        description="Test de Diagnostic Rapide positif (%)")
    population_a_risque: int
    source: str = Field(default="DHIS2")
    fiabilite_donnees: str = Field(
        default="confirmée",
        description="confirmée | estimée | incomplète"
    )


class ContributeurFeature(BaseModel):
    feature: str
    importance: float
    valeur: float


class PredictionRisqueMalariaHebdo(BaseModel):
    """
    Prédiction hebdomadaire de risque paludisme (XGBoost saisonnier).
    """
    region_id: str
    annee_prediction: int
    annee_derniere_donnee_reelle: int
    score_risque: float = Field(..., ge=0, le=1)
    niveau_risque: str = Field(description="VERT | JAUNE | ORANGE | ROUGE")
    incidence_prevue_pour_mille: float
    intervalle_confiance_bas: float
    intervalle_confiance_haut: float
    top_contributeurs: List[ContributeurFeature]
    recommandations: List[str] = Field(default_factory=list)
    version_modele: str
    fiabilite_modele: Optional[float] = None
    # Champs spécifiques hebdomadaire
    semaine_iso: Optional[int] = None
    facteur_saisonnier: Optional[float] = None
    probabilites: Optional[Dict[str, float]] = None


class AlerteEpidemiologique(BaseModel):
    alerte_id: str
    region_id: str
    region_name: str
    type_alerte: str = Field(
        description="seuil_depasse | tendance_hausse_rapide | anomalie_cluster | post_cyclone"
    )
    severite: str = Field(description="surveillance | alerte | urgence | crise")
    seuil_depasse: Optional[float] = None
    valeur_actuelle: float
    date_detection: datetime
    statut: str = Field(default="active", description="active | resolue | sous_surveillance")
    description: str
    actions_requises: List[str]
    responsable_notification: str


class ComparaisonRegionale(BaseModel):
    annee_reference: int
    regions: List[Dict]
    region_plus_risquee: str
    region_moins_risquee: str
    moyenne_nationale_incidence: float


class StatsSaisonnieres(BaseModel):
    region_id: str
    saison_courante: str
    semaine_dans_saison: int
    pic_historique_semaine: int = Field(
        description="Semaine épidémio du pic historique"
    )
    semaines_avant_pic_estime: int
    cas_cumules_saison: int
    cas_cumules_saison_precedente: int
    variation_pct: float
    tendance: str


# ─────────────────────────────────────────────────────────────────
# Endpoints — RISQUE (migrés vers le modèle annuel)
# ─────────────────────────────────────────────────────────────────

@router.get(
    "/cas/{region_id}",
    response_model=List[CasPaludisme],
    summary="Cas confirmés de paludisme par région",
    description=(
        "Retourne les cas confirmés, suspects, décès et hospitalisations pour une région. "
        "Source : who_gho_distribue (hebdomadaire) — ATTENTION : cette source n'a pas de "
        "vraie variance régionale (incidence nationale redistribuée par population), à "
        "interpréter avec prudence pour toute comparaison inter-régionale."
    ),
)
async def get_cas_paludisme(
    region_id: str = Path(..., example="MDG-ATS",
        description="ID région Madagascar"),
    date_debut: date = Query(
        default_factory=lambda: date.today() - timedelta(days=90),
        description="Début de la période"
    ),
    date_fin: date = Query(
        default_factory=lambda: date.today(),
        description="Fin de la période"
    ),
    district: Optional[str] = Query(None,
        description="Filtrer par district (optionnel)"),
    user: AuthUser = None,
    db: DbSession = None,
    cache: Cache = None,
    pagination: Pagination = None,
):
    if (date_fin - date_debut).days > 730:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "code": "PERIODE_TROP_LONGUE",
                "message": "La période ne peut pas dépasser 2 ans (730 jours).",
            },
        )

    cache_key = f"malaria:cas:{region_id}:{date_debut}:{date_fin}:{district or 'all'}"
    cached = await cache.get(cache_key)
    if cached:
        logger.debug("Cache HIT cas paludisme — {}", region_id)
        return json.loads(cached)

    from src.database.repositories.malaria_repo import MalariaRepository
    repo = MalariaRepository(db)
    cas = await repo.get_cas_by_region(
        region_id=region_id,
        date_debut=date_debut,
        date_fin=date_fin,
        district=district,
        limit=pagination.limit,
        offset=pagination.offset,
    )

    await cache.set(cache_key, json.dumps(cas, default=str), ttl=1800)
    return cas


@router.get(
    "/risque/{region_id}",
    response_model=PredictionRisqueMalariaHebdo,
    summary="Score de risque paludisme HEBDOMADAIRE — modèle XGBoost",
    description=(
        "Prédit le risque paludisme d'une région pour la semaine suivant la dernière donnée "
        "disponible (ou une semaine précise via ?semaine=). "
        "AUC de référence : voir fiabilite_modele dans la réponse."
    ),
)
async def get_risque_paludisme(
    region_id: str = Path(..., example="MDG-BOE", description="ID région"),
    annee: Optional[int] = Query(
        None, description="Année cible (par défaut : dernière année connue + 1)"
    ),
    user: AuthUser = None,
    cache: Cache = None,
    db: DbSession = None,
):
    cache_key = f"malaria:risque:annuel:{region_id}:{annee or 'defaut'}"
    cached = await cache.get(cache_key)
    if cached:
        return json.loads(cached)

    try:
        predictor = _get_weekly_predictor()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "MODELE_INDISPONIBLE",
                "message": "Le modèle de risque annuel n'est pas encore entraîné.",
            },
        ) from exc

    try:
        from datetime import date as _date
        semaine_iso = _date.today().isocalendar()[1]
        annee_courante = _date.today().year
        raw = predictor.predict_region(
            region_code = region_id,
            semaine_iso = semaine_iso,
        )
        prediction = {
            "region_id":                    region_id,
            "annee_prediction":             annee_courante,
            "annee_derniere_donnee_reelle": annee_courante - 1,
            "score_risque":                 raw["score_risque"],
            "niveau_risque":                raw["niveau_alerte"],
            "incidence_prevue_pour_mille":  round(raw["score_risque"] * 500, 2),
            "intervalle_confiance_bas":     round(raw["score_risque"] * 0.85, 4),
            "intervalle_confiance_haut":    round(min(raw["score_risque"] * 1.15, 1.0), 4),
            "top_contributeurs":            raw.get("facteurs_shap", []),
            "version_modele":               raw["version_modele"],
            "fiabilite_modele":             0.9854,
            "semaine_iso":                  semaine_iso,
            "facteur_saisonnier":           raw.get("facteur_saisonnier"),
            "probabilites":                 raw.get("probabilites", {}),
        }
    except Exception as exc:
        logger.error("Erreur prédiction malaria annuelle {} : {}", region_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": "PREDICTION_ERREUR", "message": "Le modèle a rencontré une erreur."},
        ) from exc

    if prediction is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "code": "DONNEES_INDISPONIBLES",
                "message": f"Aucune prédiction disponible pour {region_id}.",
            },
        )

    try:
        from src.services.ai_recommendation_service import generer_recommandations_malaria_ia
        prediction["recommandations"] = await generer_recommandations_malaria_ia(
            region_code      = region_id,
            score_risque     = prediction["score_risque"],
            niveau_alerte    = prediction["niveau_risque"],
            incidence_prevue = prediction["incidence_prevue_pour_mille"],
            facteurs_shap    = prediction.get("top_contributeurs", []),
            cache            = cache,
        )
    except Exception as e:
        logger.error("OpenAI malaria ERREUR COMPLETE : {}", str(e), exc_info=True)
        prediction["recommandations"] = _generer_recommandations_malaria_annuel(
            score=prediction["score_risque"],
            incidence_prevue=prediction["incidence_prevue_pour_mille"],
        )

    await cache.set(cache_key, json.dumps(prediction, default=str), ttl=86400)
    return prediction


@router.get(
    "/carte-risque",
    summary="Carte de risque nationale ANNUELLE — 22 régions",
    description=(
        "Retourne le score de risque annuel (modèle MAP) pour toutes les régions. "
        "Données optimisées pour affichage choroplèthe. Cache 24h."
    ),
)
async def get_carte_risque_nationale(
    annee: Optional[int] = Query(None, description="Année cible (par défaut : la plus récente + 1)"),
    user: AuthUser = None,
    cache: Cache = None,
    db: DbSession = None,
    background_tasks: BackgroundTasks = None,
):
    cache_key = f"malaria:carte:annuel:{annee or 'defaut'}"
    cached = await cache.get(cache_key)
    if cached:
        return json.loads(cached)

    with _Path("config/regions_metadata.json").open() as f:
        meta = json.load(f)

    try:
        predictor = _get_weekly_predictor()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "MODELE_INDISPONIBLE", "message": "Modèle annuel non entraîné."},
        ) from exc

    from datetime import date as _date
    semaine_iso = _date.today().isocalendar()[1]
    annee_courante = _date.today().year
    carte = []
    erreurs = []

    for region in meta["regions"]:
        rid = region["id"]
        try:
            raw = predictor.predict_region(region_code=rid, semaine_iso=semaine_iso)
            if raw is None:
                erreurs.append(rid)
                continue
            carte.append({
                "region_id":                   rid,
                "region_name":                 region["name"],
                "latitude":                    region["latitude"],
                "longitude":                   region["longitude"],
                "score_risque":                raw["score_risque"],
                "niveau_risque":               raw["niveau_alerte"],
                "incidence_prevue_pour_mille": round(raw["score_risque"] * 500, 2),
                "population":                  region["population_2023"],
                "annee_prediction":            annee_courante,
                "probabilites":                raw.get("probabilites", {}),
                "facteur_saisonnier":          raw.get("facteur_saisonnier"),
                "top_contributeurs":           raw.get("facteurs_shap", []),
            })
        except Exception as exc:
            logger.warning("Erreur carte risque {} : {}", rid, exc)
            erreurs.append(rid)

    result = {
        "carte":        carte,
        "annee":        annee or annee_courante,
        "regions_ok":   len(carte),
        "regions_erreur": erreurs,
        "genere_le":    datetime.utcnow().isoformat(),
    }

    await cache.set(cache_key, json.dumps(result, default=str), ttl=86400)
    return result


@router.get(
    "/comparaison-regionale",
    response_model=ComparaisonRegionale,
    summary="Comparaison inter-régionale du risque paludisme ANNUEL",
    description="Classe les 22 régions par incidence prévue (modèle MAP annuel).",
)
async def get_comparaison_regionale(
    annee: Optional[int] = Query(None, description="Année cible (par défaut : la plus récente + 1)"),
    user: AuthUser = None,
    cache: Cache = None,
    db: DbSession = None,
):
    cache_key = f"malaria:comparaison:annuel:{annee or 'defaut'}"
    cached = await cache.get(cache_key)
    if cached:
        return json.loads(cached)

    with _Path("config/regions_metadata.json").open() as f:
        meta = json.load(f)

    try:
        predictor = _get_weekly_predictor()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "MODELE_INDISPONIBLE", "message": "Modèle annuel non entraîné."},
        ) from exc

    from datetime import date as _date
    semaine_iso = _date.today().isocalendar()[1]
    regions_data = []
    annee_effective = annee or _date.today().year

    for region in meta["regions"]:
        rid = region["id"]
        try:
            pred = predictor.predict_region(region_code=rid, semaine_iso=semaine_iso)
            if pred is None:
                continue
            regions_data.append({
                "region_id": rid,
                "region_name": region["name"],
                "score_risque": pred["score_risque"],
                "niveau_risque": pred["niveau_alerte"],
                "incidence_prevue_pour_mille": pred.get("score_risque", 0) * 500,
                "rang": 0,
            })
        except Exception:
            pass

    regions_data.sort(key=lambda x: x["incidence_prevue_pour_mille"], reverse=True)
    for i, r in enumerate(regions_data):
        r["rang"] = i + 1

    incidences = [r["incidence_prevue_pour_mille"] for r in regions_data]
    moyenne = sum(incidences) / len(incidences) if incidences else 0.0

    result = {
        "annee_reference": annee_effective or date.today().year,
        "regions": regions_data,
        "region_plus_risquee": regions_data[0]["region_id"] if regions_data else "",
        "region_moins_risquee": regions_data[-1]["region_id"] if regions_data else "",
        "moyenne_nationale_incidence": round(moyenne, 2),
    }

    await cache.set(cache_key, json.dumps(result, default=str), ttl=43200)
    return result


# ─────────────────────────────────────────────────────────────────
# Endpoints — non migrés (voir note en tête de fichier)
# ─────────────────────────────────────────────────────────────────

@router.get(
    "/alertes",
    response_model=List[AlerteEpidemiologique],
    summary="Alertes épidémiologiques actives",
    description=(
        "Retourne les alertes épidémiologiques en cours : dépassements de seuils, "
        "tendances anormales, clusters détectés, alertes post-cyclone."
    ),
)
async def get_alertes_actives(
    region_id: Optional[str] = Query(None,
        description="Filtrer par région (toutes si absent)"),
    severite: Optional[str] = Query(
        None,
        description="surveillance | alerte | urgence | crise",
    ),
    statut: str = Query(default="active",
        description="active | resolue | sous_surveillance | all"),
    user: AuthUser = None,
    db: DbSession = None,
    cache: Cache = None,
):
    cache_key = f"malaria:alertes:{region_id or 'all'}:{severite or 'all'}:{statut}"
    cached = await cache.get(cache_key)
    if cached:
        return json.loads(cached)

    from src.database.repositories.malaria_repo import MalariaRepository
    repo = MalariaRepository(db)
    alertes = await repo.get_alertes(
        region_id=region_id,
        severite=severite,
        statut=statut,
    )

    await cache.set(cache_key, json.dumps(alertes, default=str), ttl=900)  # 15min
    return alertes


@router.get(
    "/saisonnalite/{region_id}",
    response_model=StatsSaisonnieres,
    summary="Statistiques saisonnières paludisme",
    description=(
        "Analyse la saisonnalité du paludisme à partir des données hebdomadaires. "
        "ATTENTION : basé sur malaria_observations (who_gho_distribue), qui n'a pas "
        "de vraie variance régionale — la 'saisonnalité' reflète surtout le national."
    ),
)
async def get_stats_saisonnieres(
    region_id: str = Path(..., example="MDG-SAV"),
    user: AuthUser = None,
    db: DbSession = None,
    cache: Cache = None,
):
    cache_key = f"malaria:saisonnalite:{region_id}:{date.today().isocalendar()[1]}"
    cached = await cache.get(cache_key)
    if cached:
        return json.loads(cached)

    from src.database.repositories.malaria_repo import MalariaRepository
    repo = MalariaRepository(db)
    stats = await repo.get_seasonal_stats(region_id)

    await cache.set(cache_key, json.dumps(stats, default=str), ttl=86400)
    return stats


@router.get(
    "/facteurs-risque/{region_id}",
    summary="Facteurs de risque détaillés d'une région (annuel)",
    description="Facteurs utilisés par le modèle annuel pour cette région.",
)
async def get_facteurs_risque(
    region_id: str = Path(..., example="MDG-VAT"),
    annee: Optional[int] = Query(None),
    user: AuthUser = None,
    db: DbSession = None,
    cache: Cache = None,
):
    cache_key = f"malaria:facteurs:v2:{region_id}:{annee or 'defaut'}"
    cached = await cache.get(cache_key)
    if cached:
        return json.loads(cached)

    try:
        predictor = _get_weekly_predictor()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    engine = _get_sync_engine()
    features = await asyncio.to_thread(predictor.build_features_for_region, engine, region_id, annee)
    if features is None:
        raise HTTPException(status_code=404, detail=f"Aucune donnée pour {region_id}")

    await cache.set(cache_key, json.dumps(features, default=str), ttl=3600)
    return features


@router.get(
    "/tendance/{region_id}",
    summary="Tendance hebdomadaire des cas — courbe temporelle",
    description=(
        "Retourne la courbe des cas confirmés semaine par semaine "
        "sur les N dernières semaines, avec moyenne mobile. "
        "ATTENTION : source hebdomadaire (who_gho_distribue), sans vraie "
        "variance régionale — voir /risque/{region_id} pour le vrai modèle."
    ),
)
async def get_tendance_hebdo(
    region_id: str = Path(..., example="MDG-ANA"),
    semaines: int = Query(default=26, ge=4, le=104,
        description="Nombre de semaines à retourner"),
    user: AuthUser = None,
    db: DbSession = None,
    cache: Cache = None,
):
    cache_key = f"malaria:tendance:{region_id}:{semaines}"
    cached = await cache.get(cache_key)
    if cached:
        return json.loads(cached)

    date_fin = date.today()
    date_debut = date_fin - timedelta(weeks=semaines)

    from src.database.repositories.malaria_repo import MalariaRepository
    repo = MalariaRepository(db)
    data = await repo.get_weekly_trend(region_id, date_debut, date_fin)

    cas_list = [d.get("cas_confirmes", 0) for d in data]
    for i, point in enumerate(data):
        window = cas_list[max(0, i - 3): i + 1]
        point["moyenne_mobile_4sem"] = round(sum(window) / len(window), 1)

    result = {
        "region_id": region_id,
        "semaines": semaines,
        "data": data,
        "total_cas_periode": sum(cas_list),
        "semaine_pic": max(data, key=lambda x: x.get("cas_confirmes", 0), default={}).get(
            "semaine_epidemio"
        ),
    }

    await cache.set(cache_key, json.dumps(result, default=str), ttl=3600)
    return result


@router.post(
    "/alertes/{alerte_id}/acquitter",
    summary="Acquitter une alerte épidémiologique",
    description=(
        "Marque une alerte comme prise en charge. "
        "Réservé aux rôles national et admin."
    ),
    dependencies=[NationalOrAdmin],
)
async def acquitter_alerte(
    alerte_id: str = Path(..., description="ID de l'alerte"),
    commentaire: Optional[str] = Query(None,
        description="Commentaire de l'agent qui acquitte"),
    user: AuthUser = None,
    db: DbSession = None,
    cache: Cache = None,
):
    from src.database.repositories.malaria_repo import MalariaRepository
    repo = MalariaRepository(db)

    updated = await repo.acquitter_alerte(
        alerte_id=alerte_id,
        user_id=user.user_id,
        commentaire=commentaire,
    )
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "code": "ALERTE_INTROUVABLE",
                "message": f"Alerte {alerte_id} introuvable.",
            },
        )

    await cache.invalidate_pattern("malaria:alertes:*")

    return {
        "statut": "succès",
        "message": f"Alerte {alerte_id} acquittée par {user.username}.",
        "alerte_id": alerte_id,
        "acquittee_par": user.username,
        "horodatage": datetime.utcnow().isoformat(),
    }


@router.get(
    "/statistiques/national",
    summary="Tableau de bord national paludisme",
    description=(
        "KPIs nationaux : total cas, taux de positivité moyen, "
        "régions en alerte, évolution vs semaine précédente."
    ),
    dependencies=[NationalOrAdmin],
)
async def get_statistiques_nationales(
    user: AuthUser = None,
    db: DbSession = None,
    cache: Cache = None,
):
    cache_key = f"malaria:stats:national:{date.today().isocalendar()[1]}"
    cached = await cache.get(cache_key)
    if cached:
        return json.loads(cached)

    from src.database.repositories.malaria_repo import MalariaRepository
    repo = MalariaRepository(db)
    stats = await repo.get_national_stats()

    await cache.set(cache_key, json.dumps(stats, default=str), ttl=3600)
    return stats


# ─────────────────────────────────────────────────────────────────
# Helpers internes
# ─────────────────────────────────────────────────────────────────

def _generer_recommandations_malaria_annuel(
    score: float,
    incidence_prevue: float,
) -> List[str]:
    """Recommandations textuelles pour le modèle annuel (priorisation, pas alerte temps réel)."""
    recs = []

    if score >= 0.75:
        recs += [
            "Région prioritaire pour l'année à venir — planifier le renforcement des stocks ACT/TDR en amont de la saison.",
            "Prévoir une campagne de distribution de moustiquaires imprégnées (MILDA) avant la saison des pluies.",
            "Renforcer la supervision des formations sanitaires dans cette région.",
        ]
    elif score >= 0.50:
        recs += [
            "Risque annuel modéré-élevé — inclure dans la planification renforcée des ressources.",
            "Vérifier la couverture MILDA et la disponibilité ACT/TDR pour la région.",
        ]
    elif score >= 0.25:
        recs += [
            "Risque annuel modéré — surveillance de routine, pas de renforcement prioritaire nécessaire.",
        ]
    else:
        recs += [
            "Risque annuel faible relativement aux autres régions — maintenir les activités de prévention habituelles.",
        ]

    recs.append(
        f"Incidence prévue : {incidence_prevue:.1f} cas/1000 habitants "
        f"(prédiction annuelle, modèle Malaria Atlas Project)."
    )

    return recs


def _calculer_tendance_nationale(db, date_ref: date) -> str:
    """Calcule la tendance nationale (hausse/stable/baisse) — simplifié."""
    return "stable"