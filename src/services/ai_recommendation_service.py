"""
src/services/ai_recommendation_service.py
==========================================
Service de recommandations dynamiques via OpenAI GPT-4o-mini.
Remplace les recommandations statiques pour malaria et nutrition.

Stratégie :
  - Cache Redis 24h (même région + niveau = même réponse)
  - Fallback sur recommandations statiques si OpenAI indisponible
  - Prompt contextualisé : région, saison, score, données épidémiologiques
  - Coût estimé : ~$0.0001 par appel (GPT-4o-mini)
"""
from __future__ import annotations

import json
import hashlib
from datetime import date
from typing import Any, Dict, List, Optional

from loguru import logger


# ── Noms des régions pour le prompt ──────────────────────────────────────────
REGION_NAMES = {
    "MDG-ANA": "Analamanga", "MDG-VAK": "Vakinankaratra",
    "MDG-ITM": "Itasy", "MDG-BMT": "Bongolava",
    "MDG-MAT": "Matsiatra Ambony", "MDG-ATI": "Amoron'i Mania",
    "MDG-VAT": "Vatovavy", "MDG-FIT": "Fitovinany",
    "MDG-ANO": "Atsimo-Atsinanana", "MDG-ATS": "Atsinanana",
    "MDG-ANA2": "Analanjirofo", "MDG-ALA": "Alaotra-Mangoro",
    "MDG-BOE": "Boeny", "MDG-SOF": "Sofia",
    "MDG-MEN": "Melaky", "MDG-MEN2": "Menabe",
    "MDG-DIA": "Diana", "MDG-SAV": "Sava",
    "MDG-IHO": "Ihorombe", "MDG-ASO": "Atsimo-Andrefana",
    "MDG_AND": "Androy", "MDG-AAN": "Anosy",
}

# ── Profil alimentaire par région (pour les recettes) ────────────────────────
REGION_FOOD_PROFILE = {
    "MDG-ANA": ["riz", "manioc", "pomme de terre", "légumes verts"],
    "MDG_AND": ["manioc", "maïs", "haricots", "patate douce"],
    "MDG-ASO": ["maïs", "manioc", "patate douce", "poisson"],
    "MDG-ATS": ["riz", "fruit à pain", "poisson", "vanille"],
    "MDG-BOE": ["riz", "poisson", "patate douce", "arachides"],
    "MDG-SOF": ["riz", "manioc", "poisson", "arachides"],
    "MDG-DIA": ["riz", "fruit à pain", "poisson", "ylang-ylang"],
    "MDG-SAV": ["riz", "vanille", "girofle", "poisson"],
}
DEFAULT_FOODS = ["riz", "manioc", "haricots", "légumes locaux"]

def _saison_actuelle() -> str:
    mois = date.today().month
    if mois in [11, 12, 1, 2, 3]:
        return "saison des pluies (cyclonique)"
    elif mois in [4, 5]:
        return "fin de saison des pluies / début récoltes"
    elif mois in [6, 7, 8]:
        return "saison sèche"
    else:
        return "début saison des pluies"

def _cache_key(type_risque: str, region_code: str, niveau: str) -> str:
    raw = f"ai_reco:{type_risque}:{region_code}:{niveau}:{date.today().isoformat()}"
    return hashlib.md5(raw.encode()).hexdigest()


# ═══════════════════════════════════════════════════════════════════════════════
# SERVICE PRINCIPAL
# ═══════════════════════════════════════════════════════════════════════════════

async def generer_recommandations_malaria_ia(
    region_code: str,
    score_risque: float,
    niveau_alerte: str,
    incidence_prevue: float,
    facteurs_shap: List[Dict],
    cache=None,
) -> List[str]:
    """
    Génère des recommandations malaria dynamiques via GPT-4o-mini.
    Fallback sur recommandations statiques si OpenAI indisponible.
    """
    # 1. Vérifier le cache Redis
    if cache:
        key = _cache_key("malaria", region_code, niveau_alerte)
        cached = await cache.get(key)
        if cached:
            logger.debug("Recommandations malaria depuis cache — {}", region_code)
            return json.loads(cached)

    # 2. Préparer le contexte
    region_name = REGION_NAMES.get(region_code, region_code)
    saison = _saison_actuelle()
    semaine = date.today().isocalendar()[1]

    # Top facteurs SHAP lisibles
    facteurs_lisibles = []
    for f in facteurs_shap[:3]:
        nom = f.get("feature", "").replace("_", " ")
        facteurs_lisibles.append(nom)

    prompt = f"""Tu es un expert en santé publique spécialisé en épidémiologie du paludisme à Madagascar.

Contexte de la prédiction IA HealthyShield :
- Région : {region_name} ({region_code})
- Semaine ISO : {semaine} — {saison}
- Score de risque paludisme : {score_risque:.3f} / 1.0
- Niveau d'alerte : {niveau_alerte}
- Incidence prévue : {incidence_prevue:.1f} cas pour 1 000 habitants
- Principaux facteurs déclencheurs (SHAP) : {', '.join(facteurs_lisibles) if facteurs_lisibles else 'données insuffisantes'}

Génère exactement 4 recommandations concrètes et actionnables pour les coordinateurs UNICEF et agents de santé de cette région.
Les recommandations doivent être :
- Spécifiques à la région {region_name} et à la saison actuelle ({saison})
- Adaptées au niveau d'alerte {niveau_alerte}
- Pratiques et immédiatement applicables sur le terrain à Madagascar
- Variées (prévention, traitement, surveillance, communication)

Réponds UNIQUEMENT avec un tableau JSON de 4 strings, sans explication ni markdown.
Exemple : ["Recommandation 1", "Recommandation 2", "Recommandation 3", "Recommandation 4"]"""

    # 3. Appel OpenAI
    try:
        recommandations = await _appel_openai(prompt)
        if recommandations and cache:
            key = _cache_key("malaria", region_code, niveau_alerte)
            await cache.set(key, json.dumps(recommandations), ttl=86400)
        return recommandations
    except Exception as e:
        logger.warning("OpenAI malaria échoué pour {} : {} — fallback statique", region_code, e)
        return _recommandations_malaria_statiques(score_risque, incidence_prevue)


async def generer_recommandations_nutrition_ia(
    region_code: str,
    score_risque: float,
    niveau_risque: str,
    gam_prevu_pct: float,
    features: Dict,
    cache=None,
) -> Dict[str, Any]:
    """
    Génère recommandations ET recettes nutritionnelles via GPT-4o-mini.
    Retourne : {"recommandations": [...], "recettes": [...]}
    """
    # 1. Cache Redis
    if cache:
        key = _cache_key("nutrition", region_code, niveau_risque)
        cached = await cache.get(key)
        if cached:
            logger.debug("Recommandations nutrition depuis cache — {}", region_code)
            return json.loads(cached)

    # 2. Contexte
    region_name = REGION_NAMES.get(region_code, region_code)
    saison = _saison_actuelle()
    aliments = REGION_FOOD_PROFILE.get(region_code, DEFAULT_FOODS)
    fcs = features.get("score_fcs", 35)
    en_soudure = features.get("en_soudure", False)

    prompt = f"""Tu es un expert en nutrition humanitaire de l'UNICEF spécialisé à Madagascar.

Contexte de la prédiction IA HealthyShield :
- Région : {region_name} ({region_code})
- Saison : {saison}{' — PÉRIODE DE SOUDURE ALIMENTAIRE' if en_soudure else ''}
- GAM prévu sur 30 jours : {gam_prevu_pct:.1f}% (seuil OMS urgence = 10%, crise = 15%)
- Niveau de risque nutritionnel : {niveau_risque}
- Score de consommation alimentaire (FCS) : {fcs:.0f}/112 {'⚠️ très faible' if fcs < 21 else '⚠️ faible' if fcs < 35 else ''}
- Aliments disponibles dans la région : {', '.join(aliments)}

Génère une réponse JSON avec exactement deux clés :

1. "recommandations" : liste de 4 recommandations concrètes pour les agents de santé UNICEF
   - Adaptées au GAM de {gam_prevu_pct:.1f}% et à la saison {saison}
   - Spécifiques à la région {region_name}
   - Protocoles OMS/UNICEF (PCIMA, RUTF, ANJE, SEECALINE selon le niveau)

2. "recettes" : liste de 3 recettes nutritives locales pour enfants 6-59 mois et femmes enceintes
   - Utilisant les aliments disponibles : {', '.join(aliments)}
   - Format de chaque recette : {{"nom": "...", "ingredients": ["..."], "preparation": "...", "valeur_nutritive": "...", "population_cible": "..."}}
   - Recettes simples, réalisables sans équipement sophistiqué en milieu rural Madagascar

Réponds UNIQUEMENT avec le JSON, sans markdown ni explication.
Format : {{"recommandations": ["...", "...", "...", "..."], "recettes": [{{"nom": "...", "ingredients": [...], "preparation": "...", "valeur_nutritive": "...", "population_cible": "..."}}]}}"""

    # 3. Appel OpenAI
    try:
        result = await _appel_openai_json(prompt)
        if result and cache:
            key = _cache_key("nutrition", region_code, niveau_risque)
            await cache.set(key, json.dumps(result, ensure_ascii=False), ttl=86400)
        return result
    except Exception as e:
        logger.warning("OpenAI nutrition échoué pour {} : {} — fallback statique", region_code, e)
        return {
            "recommandations": _recommandations_nutrition_statiques(gam_prevu_pct, fcs),
            "recettes": _recettes_statiques(region_code),
        }


# ═══════════════════════════════════════════════════════════════════════════════
# APPELS OPENAI
# ═══════════════════════════════════════════════════════════════════════════════

async def _appel_openai(prompt: str) -> List[str]:
    """Appel OpenAI pour une liste de strings."""
    from openai import AsyncOpenAI
    from config.settings import settings

    client = AsyncOpenAI(api_key=settings.openai_api_key)

    response = await client.chat.completions.create(
        model       = "gpt-4o-mini",
        messages    = [{"role": "user", "content": prompt}],
        temperature = 0.7,
        max_tokens  = 600,
    )

    content = response.choices[0].message.content.strip()
    # Nettoyer les éventuels markdown
    content = content.replace("```json", "").replace("```", "").strip()
    result = json.loads(content)

    if isinstance(result, list):
        return [str(r) for r in result]
    raise ValueError(f"Format inattendu OpenAI : {type(result)}")


async def _appel_openai_json(prompt: str) -> Dict:
    """Appel OpenAI pour un dict JSON (recommandations + recettes)."""
    from openai import AsyncOpenAI
    from config.settings import settings

    client = AsyncOpenAI(api_key=settings.openai_api_key)

    response = await client.chat.completions.create(
        model       = "gpt-4o-mini",
        messages    = [{"role": "user", "content": prompt}],
        temperature = 0.7,
        max_tokens  = 1200,
    )

    content = response.choices[0].message.content.strip()
    content = content.replace("```json", "").replace("```", "").strip()
    result = json.loads(content)

    if isinstance(result, dict):
        return result
    raise ValueError(f"Format inattendu OpenAI : {type(result)}")


# ═══════════════════════════════════════════════════════════════════════════════
# FALLBACKS STATIQUES (si OpenAI indisponible)
# ═══════════════════════════════════════════════════════════════════════════════

def _recommandations_malaria_statiques(score: float, incidence: float) -> List[str]:
    if score >= 0.75:
        return [
            "Région prioritaire — renforcer les stocks ACT/TDR avant la saison des pluies.",
            "Planifier une campagne de distribution de moustiquaires (MILDA).",
            "Renforcer la supervision des formations sanitaires dans cette région.",
            f"Incidence prévue : {incidence:.1f} cas/1000 habitants — mobilisation urgente.",
        ]
    elif score >= 0.50:
        return [
            "Risque modéré-élevé — inclure dans la planification renforcée des ressources.",
            "Vérifier la couverture MILDA et la disponibilité ACT/TDR pour la région.",
            "Intensifier les activités de sensibilisation communautaire.",
            f"Incidence prévue : {incidence:.1f} cas/1000 — surveillance hebdomadaire.",
        ]
    else:
        return [
            "Risque modéré — surveillance de routine maintenue.",
            "Poursuivre les activités de prévention habituelles.",
            "Maintenir les stocks TDR et ACT à niveau standard.",
            f"Incidence prévue : {incidence:.1f} cas/1000 — pas d'action d'urgence.",
        ]


def _recommandations_nutrition_statiques(gam: float, fcs: float) -> List[str]:
    if gam >= 15:
        return [
            "Situation de CRISE — déclencher le protocole PCIMA immédiatement.",
            "Mobiliser les stocks RUTF / Plumpy'Nut en urgence.",
            "Activer les Unités de Nutrition Thérapeutique Ambulatoire (UNTA).",
            "Notifier UNICEF et le Cluster Nutrition pour appui logistique.",
        ]
    elif gam >= 10:
        return [
            "Seuil d'URGENCE (GAM ≥ 10%) — intervention renforcée requise.",
            "Intensifier le dépistage actif dans les CSB.",
            "Lancer des distributions de suppléments alimentaires (RUSF).",
            "Renforcer les activités ANJE (Alimentation Nourrisson et Jeune Enfant).",
        ]
    else:
        return [
            "Seuil d'ALERTE nutrition — surveillance renforcée.",
            "Organiser des séances de nutrition communautaire (SEECALINE).",
            "Promouvoir la diversification alimentaire et les pratiques ANJE.",
            "Assurer le suivi de la croissance mensuel dans les CSB.",
        ]


def _recettes_statiques(region_code: str) -> List[Dict]:
    aliments = REGION_FOOD_PROFILE.get(region_code, DEFAULT_FOODS)
    return [
        {
            "nom": "Bouillie enrichie au manioc et arachides",
            "ingredients": ["manioc râpé", "farine d'arachide", "sucre", "sel", "eau"],
            "preparation": "Faire bouillir le manioc râpé 20 min, ajouter la farine d'arachide et mélanger. Sucrer légèrement.",
            "valeur_nutritive": "Riche en glucides, protéines végétales et graisses essentielles",
            "population_cible": "Enfants 6-24 mois",
        },
        {
            "nom": f"Soupe de {aliments[0]} aux légumes verts",
            "ingredients": [aliments[0], "feuilles vertes locales", "huile", "sel", "oignon"],
            "preparation": "Faire revenir l'oignon, ajouter les légumes et le féculent. Cuire 25 min à feu moyen.",
            "valeur_nutritive": "Source de vitamines A, C, fer et fibres",
            "population_cible": "Femmes enceintes et allaitantes",
        },
        {
            "nom": "Purée enrichie aux haricots",
            "ingredients": ["haricots cuits", "huile de palme", "sel", "ail", "eau"],
            "preparation": "Écraser les haricots cuits, ajouter l'huile et l'ail. Mélanger jusqu'à consistance crémeuse.",
            "valeur_nutritive": "Excellente source de protéines végétales et fer",
            "population_cible": "Enfants 12-59 mois",
        },
    ]