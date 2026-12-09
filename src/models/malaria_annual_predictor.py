"""
src/models/malaria_annual_predictor.py
=========================================
Inférence pour le modèle de risque paludisme ANNUEL (voir
ml/training_scripts/train_malaria_annual.py et la conversation associée).

Remplace l'usage du modèle hebdomadaire (XGBoost sur malaria_observations,
sans vraie variance régionale) dans les endpoints prioritaires de
src/api/routers/malaria.py.

Usage :
    predictor = MalariaAnnualPredictor.load()
    pred = predictor.predict_region(engine, "MDG-ANA")
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from loguru import logger

MODEL_PATH_DEFAULT = Path("data/models/malaria_annual_latest.pkl")

NIVEAU_RISQUE_LABELS = {
    0: "faible", 1: "moyen", 2: "élevé", 3: "très élevé",
}

MALARIA_FEATURE_NAMES = [
    "incidence_lag1",
    "incidence_lag2",
    "prevalence_lag1",
    "mortalite_lag1",
    "latitude",
    "longitude",
    "altitude_m",
    "zone_climatique_encoded",
    "endemicite_encoded",
    "indice_vulnerabilite",
    "temp_moy_annee",
    "precip_totale_annee",
    "humidite_moy_annee",
    "climat_disponible",
]


class MalariaAnnualModelNotFoundError(RuntimeError):
    pass


class MalariaAnnualPredictor:
    """
    Charge l'artefact entraîné par train_malaria_annual.py (scaler,
    régresseur d'incidence, classifieur risque_eleve, feature_names) et
    expose des méthodes pour construire les features d'une région et
    prédire son risque paludisme pour l'année courante (ou une année
    demandée si les lags nécessaires existent en base).
    """

    def __init__(self, artefact: Dict[str, Any]):
        self._artefact = artefact
        self.feature_names: List[str] = artefact["feature_names"]
        self.version: str = artefact["version"]
        self.metriques_validation: Dict[str, Any] = artefact.get("metriques_validation", {})
        self._incidence_mediane_globale: float = artefact.get("incidence_mediane_globale", 0.0)

    @classmethod
    def load(cls, path: Path = MODEL_PATH_DEFAULT) -> "MalariaAnnualPredictor":
        import joblib
        if not path.exists():
            raise MalariaAnnualModelNotFoundError(
                f"Modèle annuel introuvable à {path} — lance "
                f"`python -m ml.training_scripts.train_malaria_annual` d'abord."
            )
        artefact = joblib.load(path)
        return cls(artefact)

    # ─────────────────────────────────────────────────────────────
    # Construction des features pour UNE région (réutilise la même
    # logique que build_dataset dans train_malaria_annual.py, mais pour
    # une seule région/année à la fois — nécessite une connexion sync).
    # ─────────────────────────────────────────────────────────────

    def build_features_for_region(
        self, engine, region_id: str, annee: Optional[int] = None,
    ) -> Optional[Dict[str, float]]:
        """
        Construit le vecteur de features pour une région à l'année donnée
        (par défaut : dernière année disponible + 1, càd la prédiction
        "prochaine année" à partir des derniers lags connus).

        Retourne None si les données nécessaires (au moins l'année N-1
        dans malaria_risk_annual) sont absentes pour cette région.
        """
        from sqlalchemy import text
        from src.preprocessing.geo_processor import GeoProcessor

        with engine.connect() as conn:
            rows = conn.execute(text("""
                SELECT annee, incidence_pour_mille, prevalence_pct, mortalite_pour_100k
                FROM malaria_risk_annual
                WHERE region_code = :region_id AND source = 'malaria_atlas_project'
                ORDER BY annee DESC
            """), {"region_id": region_id}).fetchall()

        if not rows:
            logger.warning("Aucune donnée malaria_risk_annual pour {}", region_id)
            return None

        derniere = rows[0]
        annee_cible = annee or (int(derniere.annee) + 1)

        lag1 = next((r for r in rows if r.annee == annee_cible - 1), None)
        lag2 = next((r for r in rows if r.annee == annee_cible - 2), None)

        if lag1 is None:
            # Pas de lag1 exact pour l'année cible → on retombe sur la
            # donnée la plus récente disponible comme proxy de "année N-1"
            lag1 = derniere

        with engine.connect() as conn:
            clim_row = conn.execute(text("""
                SELECT AVG(temperature_c) AS temp_moy,
                       SUM(precipitations_mm) AS precip_totale,
                       AVG(humidite_pct) AS humidite_moy
                FROM weather_observations
                WHERE region_id = :region_id
                  AND EXTRACT(YEAR FROM horodatage) = :annee
            """), {"region_id": region_id, "annee": annee_cible}).fetchone()

        climat_dispo = bool(clim_row and clim_row.temp_moy is not None)

        geo = GeoProcessor(db=None)
        geo_feat = geo.get_geo_features(region_id)

        features = {
            "incidence_lag1":  float(lag1.incidence_pour_mille or 0.0),
            "incidence_lag2":  float(lag2.incidence_pour_mille) if lag2 and lag2.incidence_pour_mille is not None else float(lag1.incidence_pour_mille or 0.0),
            "prevalence_lag1": float(lag1.prevalence_pct or 0.0),
            "mortalite_lag1":  float(lag1.mortalite_pour_100k or 0.0),
            "latitude":  geo_feat["latitude"],
            "longitude": geo_feat["longitude"],
            "altitude_m": geo_feat["altitude_m"],
            "zone_climatique_encoded": geo_feat["zone_climatique_encoded"],
            "endemicite_encoded": geo_feat["endemicite_encoded"],
            "indice_vulnerabilite": geo_feat["indice_vulnerabilite"],
            "temp_moy_annee":      float(clim_row.temp_moy) if climat_dispo else 0.0,
            "precip_totale_annee": float(clim_row.precip_totale) if climat_dispo else 0.0,
            "humidite_moy_annee":  float(clim_row.humidite_moy) if climat_dispo else 0.0,
            "climat_disponible":   1.0 if climat_dispo else 0.0,
        }
        features["_annee_cible"] = annee_cible
        features["_annee_lag1"] = int(lag1.annee)
        return features

    # ─────────────────────────────────────────────────────────────
    # Prédiction
    # ─────────────────────────────────────────────────────────────

    def predict(self, features: Dict[str, float]) -> Dict[str, Any]:
        """Prédit à partir d'un dict de features déjà construit."""
        X = np.array([[features.get(n, 0.0) for n in self.feature_names]], dtype=np.float32)
        X_sc = self._artefact["scaler"].transform(X)

        incidence_prevue = float(self._artefact["regressor"].predict(X_sc)[0])
        proba_risque_eleve = float(self._artefact["classifier"].predict_proba(X_sc)[0][1])

        # Intervalle approximatif depuis la dispersion des arbres du forest
        arbres_preds = np.array([
            arbre.predict(X_sc)[0] for arbre in self._artefact["regressor"].estimators_
        ])
        borne_basse = float(np.percentile(arbres_preds, 10))
        borne_haute = float(np.percentile(arbres_preds, 90))

        niveau_idx = min(3, int(proba_risque_eleve * 4))
        niveau_risque = NIVEAU_RISQUE_LABELS[niveau_idx]

        # Contributeurs simples : feature_importances × valeur observée
        # (approximation légère, pas du vrai SHAP — suffisant pour du RF ici)
        importances = self._artefact["regressor"].feature_importances_
        contributions = sorted(
            zip(self.feature_names, importances, X[0]),
            key=lambda t: -t[1]
        )[:5]
        top_contributeurs = [
            {"feature": n, "importance": round(float(imp), 4), "valeur": round(float(val), 3)}
            for n, imp, val in contributions
        ]

        return {
            "score_risque": round(proba_risque_eleve, 4),
            "niveau_risque": niveau_risque,
            "incidence_prevue_pour_mille": round(incidence_prevue, 2),
            "intervalle_confiance_bas": round(borne_basse, 2),
            "intervalle_confiance_haut": round(borne_haute, 2),
            "top_contributeurs": top_contributeurs,
            "version_modele": self.version,
            "fiabilite_modele": self.metriques_validation.get("auc_roc"),
        }

    def predict_region(
        self, engine, region_id: str, annee: Optional[int] = None
    ) -> Optional[Dict[str, Any]]:
        """Construit les features pour une région puis prédit. None si données absentes."""
        features = self.build_features_for_region(engine, region_id, annee)
        if features is None:
            return None
        pred = self.predict(features)
        pred["region_id"] = region_id
        pred["annee_prediction"] = features["_annee_cible"]
        pred["annee_derniere_donnee_reelle"] = features["_annee_lag1"]
        return pred