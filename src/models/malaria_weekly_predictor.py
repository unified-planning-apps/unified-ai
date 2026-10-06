"""
src/models/malaria_weekly_predictor.py
=======================================
Prédicteur hebdomadaire du risque paludisme.
Charge le modèle entraîné par train_malaria_weekly.py et expose
les méthodes utilisées par les routers FastAPI.
"""
from __future__ import annotations

import math
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from loguru import logger

MODEL_PATH_DEFAULT = Path("data/models/malaria_weekly_latest.pkl")

FEATURE_COLS = [
    "incidence_lag2", "incidence_lag4", "incidence_lag8",
    "tdr_lag2",        "tdr_lag4",       "tdr_lag8",
    "cas_lag2",        "cas_lag4",       "cas_lag8",
    "semaine_iso",
    "latitude",        "longitude",      "altitude_m",
    "endemicite",      "indice_vulnerabilite",
    "temp_moy_c",      "precipitations_mm",
    "humidite_pct",    "ndvi",
    "facteur_saisonnier",
]

SEUILS_SCORE = {
    "VERT":   (0.00, 0.25),
    "JAUNE":  (0.25, 0.50),
    "ORANGE": (0.50, 0.75),
    "ROUGE":  (0.75, 1.00),
}

def _facteur_saisonnalite(semaine: int) -> float:
    angle = 2 * math.pi * (semaine - 8) / 52
    base  = 1.0 - 0.65 * math.cos(angle)
    if semaine <= 4:
        base += 0.15
    return max(0.15, min(1.80, base))


class MalariaWeeklyModelNotFoundError(RuntimeError):
    pass


class MalariaWeeklyPredictor:
    """
    Prédicteur hebdomadaire risque paludisme (XGBoost 4 classes).
    Compatible avec les routers FastAPI existants (app.state.malaria_model).
    """

    def __init__(self, artefact: Dict[str, Any]):
        self._artefact  = artefact
        self.model      = artefact["model"]
        self.explainer  = artefact.get("explainer")
        self.feature_names: List[str] = artefact["feature_names"]
        self.version:  str  = artefact["version"]
        self.metriques: Dict = artefact.get("metriques", {})
        self.regions_data: Dict = artefact.get("regions_data", {})
        self.niveau_labels: Dict = artefact.get(
            "niveau_labels", {0:"VERT",1:"JAUNE",2:"ORANGE",3:"ROUGE"}
        )

    @classmethod
    def load(cls, path: Path = MODEL_PATH_DEFAULT) -> "MalariaWeeklyPredictor":
        import joblib
        if not path.exists():
            raise MalariaWeeklyModelNotFoundError(
                f"Modèle hebdomadaire introuvable à {path}\n"
                f"Lance : python -m ml.training_scripts.train_malaria_weekly"
            )
        artefact = joblib.load(path)
        logger.info(
            "MalariaWeeklyPredictor chargé — version {} | AUC-ROC {}",
            artefact.get("version","?"),
            artefact.get("metriques",{}).get("auc_roc","?"),
        )
        return cls(artefact)

    # ── Construction des features ─────────────────────────────────
    def _build_features(
        self,
        region_code:        str,
        semaine_iso:        int,
        incidence_lag2:     float = 0.0,
        incidence_lag4:     float = 0.0,
        incidence_lag8:     float = 0.0,
        tdr_lag2:           float = 0.0,
        tdr_lag4:           float = 0.0,
        tdr_lag8:           float = 0.0,
        cas_lag2:           int   = 0,
        cas_lag4:           int   = 0,
        cas_lag8:           int   = 0,
        temp_moy_c:         float = 22.0,
        precipitations_mm:  float = 80.0,
        humidite_pct:       float = 65.0,
        ndvi:               float = 0.45,
    ) -> np.ndarray:
        rdata = self.regions_data.get(region_code, {
            "lat": -19.0, "lon": 47.0, "alt": 800,
            "endemicite": 2, "pop": 500_000,
        })
        fs = _facteur_saisonnalite(semaine_iso)
        vec = [
            incidence_lag2,  incidence_lag4,  incidence_lag8,
            tdr_lag2,        tdr_lag4,        tdr_lag8,
            float(cas_lag2), float(cas_lag4), float(cas_lag8),
            float(semaine_iso),
            rdata.get("lat", -19.0),
            rdata.get("lon",  47.0),
            float(rdata.get("alt", 800)),
            float(rdata.get("endemicite", 2)),
            rdata.get("endemicite", 2) / 4.0,
            temp_moy_c,
            precipitations_mm,
            humidite_pct,
            ndvi,
            fs,
        ]
        return np.array(vec, dtype=float).reshape(1, -1)

    # ── Prédiction principale ─────────────────────────────────────
    def predict_region(
        self,
        region_code: str,
        semaine_iso: Optional[int] = None,
        meteo:       Optional[Dict] = None,
        historique:  Optional[List[Dict]] = None,
    ) -> Dict[str, Any]:
        """
        Prédit le niveau de risque paludisme pour une région/semaine.

        Args:
            region_code : code région (ex: "MDG-ANA")
            semaine_iso : semaine ISO (1-52), défaut = semaine courante
            meteo       : dict avec temp_moy_c, precipitations_mm, humidite_pct, ndvi
            historique  : liste des observations passées pour les lags

        Returns:
            dict avec score_risque, niveau_alerte, facteurs_shap, etc.
        """
        if semaine_iso is None:
            semaine_iso = date.today().isocalendar()[1]

        meteo = meteo or {}

        # Extraire les lags depuis l'historique si disponible
        lags = self._extraire_lags(historique or [])

        features = self._build_features(
            region_code       = region_code,
            semaine_iso       = semaine_iso,
            incidence_lag2    = lags.get("incidence_lag2", 0.0),
            incidence_lag4    = lags.get("incidence_lag4", 0.0),
            incidence_lag8    = lags.get("incidence_lag8", 0.0),
            tdr_lag2          = lags.get("tdr_lag2", 0.0),
            tdr_lag4          = lags.get("tdr_lag4", 0.0),
            tdr_lag8          = lags.get("tdr_lag8", 0.0),
            cas_lag2          = lags.get("cas_lag2", 0),
            cas_lag4          = lags.get("cas_lag4", 0),
            cas_lag8          = lags.get("cas_lag8", 0),
            temp_moy_c        = meteo.get("temp_moy_c",        22.0),
            precipitations_mm = meteo.get("precipitations_mm", 80.0),
            humidite_pct      = meteo.get("humidite_pct",      65.0),
            ndvi              = meteo.get("ndvi",               0.45),
        )

        # Prédiction
        proba       = self.model.predict_proba(features)[0]
        classe      = int(np.argmax(proba))
        score_risque = float(proba[2] + proba[3])   # P(élevé) + P(critique)
        niveau      = self.niveau_labels.get(classe, "VERT")

        # SHAP
        shap_values = self._compute_shap(features)

        return {
            "region_code"    : region_code,
            "semaine_iso"    : semaine_iso,
            "score_risque"   : round(score_risque, 4),
            "niveau_alerte"  : niveau,
            "probabilites"   : {
                "VERT":   round(float(proba[0]), 4),
                "JAUNE":  round(float(proba[1]), 4),
                "ORANGE": round(float(proba[2]), 4),
                "ROUGE":  round(float(proba[3]), 4),
            },
            "facteurs_shap"  : shap_values,
            "facteur_saisonnier": round(_facteur_saisonnalite(semaine_iso), 3),
            "version_modele" : self.version,
        }

    def predict_all_regions(
        self,
        semaine_iso: Optional[int] = None,
        meteo_par_region: Optional[Dict[str, Dict]] = None,
    ) -> List[Dict[str, Any]]:
        """Prédit pour les 22 régions en une seule passe."""
        resultats = []
        for region_code in self.regions_data:
            meteo = (meteo_par_region or {}).get(region_code, {})
            try:
                pred = self.predict_region(region_code, semaine_iso, meteo)
                resultats.append(pred)
            except Exception as e:
                logger.warning("Erreur prédiction {} : {}", region_code, e)
        resultats.sort(key=lambda x: x["score_risque"], reverse=True)
        return resultats

    # ── Lags ─────────────────────────────────────────────────────
    @staticmethod
    def _extraire_lags(historique: List[Dict]) -> Dict[str, float]:
        """Extrait les valeurs des observations passées pour les lags."""
        if not historique:
            return {}
        hist = sorted(historique, key=lambda x: (x.get("annee",0), x.get("semaine_iso",0)))
        lags: Dict[str, float] = {}
        offsets = {2: -2, 4: -4, 8: -8}
        for lag_name, offset in offsets.items():
            idx = offset  # index depuis la fin
            if abs(idx) <= len(hist):
                obs = hist[idx]
                lags[f"incidence_lag{lag_name}"] = float(obs.get("incidence_hebdo", 0))
                lags[f"tdr_lag{lag_name}"]       = float(obs.get("taux_positivite", 0))
                lags[f"cas_lag{lag_name}"]       = float(obs.get("cas_confirmes", 0))
        return lags

    # ── SHAP ─────────────────────────────────────────────────────
    def _compute_shap(self, features: np.ndarray) -> List[Dict]:
        """
        Calcule les 3 facteurs SHAP principaux.
        Gère les deux formats de sortie possibles de TreeExplainer :
          - XGBoost multiclasse : shap_values retourne un array 3D
            de shape (n_samples, n_features, n_classes)
          - Ancien format liste : list de (n_samples, n_features)
        """
        if self.explainer is None:
            return []
        try:
            sv = self.explainer.shap_values(features)

            # Format moderne XGBoost : ndarray 3D (1, n_features, n_classes)
            if isinstance(sv, np.ndarray) and sv.ndim == 3:
                # Sommer l'importance sur les classes élevé(2) + critique(3)
                importance = np.abs(sv[0, :, 2]) + np.abs(sv[0, :, 3])

            # Format liste : [array_classe0, array_classe1, ...]
            elif isinstance(sv, list) and len(sv) >= 4:
                importance = np.abs(sv[2][0]) + np.abs(sv[3][0])

            # Format liste avec moins de 4 classes (fallback)
            elif isinstance(sv, list):
                importance = np.abs(sv[-1][0])

            # Format 2D (binaire ou régression)
            elif isinstance(sv, np.ndarray) and sv.ndim == 2:
                importance = np.abs(sv[0])

            else:
                logger.warning("Format SHAP inattendu : {}", type(sv))
                return []

            top3_idx = np.argsort(importance)[::-1][:3]
            return [
                {
                    "feature"    : self.feature_names[int(i)],
                    "importance" : round(float(importance[i]), 4),
                    "valeur"     : round(float(features[0, i]), 4),
                }
                for i in top3_idx
            ]
        except Exception as e:
            logger.warning("SHAP échoué : {}", e)
            return []

    # ── Compatibilité router existant ────────────────────────────
    def predict(self, features_dict: Dict) -> Dict:
        """Alias pour compatibilité avec les routers existants."""
        return self.predict_region(
            region_code = features_dict.get("region_code", "MDG-ANA"),
            semaine_iso = features_dict.get("semaine_iso"),
            meteo       = features_dict.get("meteo"),
        )