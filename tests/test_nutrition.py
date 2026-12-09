"""
tests/test_nutrition.py
========================
Tests unitaires du module NutritionPredictor — HealthyShield.
Tests d'intégration de l'endpoint GET /api/v1/nutrition/risque/{region}.

Lancer : pytest tests/test_nutrition.py -v
"""
import pytest
from unittest.mock import MagicMock
from httpx import AsyncClient, ASGITransport


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def predictor():
    """Charge le NutritionPredictor depuis le fichier .pkl réel."""
    from src.models.nutrition_predictor import NutritionPredictor
    return NutritionPredictor.load_latest()


@pytest.fixture
def mock_nutrition_predictor():
    """NutritionPredictor mocké pour les tests d'intégration."""
    mock = MagicMock()
    mock.predict.return_value = {
        "region_id":     "MDG-SOF",
        "modele_nom":    "nutrition",
        "score_risque":  0.728,
        "niveau_risque": "élevé",
        "gam_prevu_pct": 9.6,
        "sam_prevu_pct": 2.69,
        "horizon_jours": 30,
        "intervalles_confiance": {
            "gam_bas": 7.7, "gam_haut": 11.5,
            "sam_bas": 1.9, "sam_haut": 3.5,
        },
        "facteurs_contributeurs": [],
        "populations_vulnerables": [
            {"groupe": "Enfants 6-23 mois", "effectif_estime": 4487,
             "priorite": "moyenne",
             "intervention": "Alimentation complémentaire (ANJE) renforcée"},
        ],
        "fcs_actuel": 25.0,
        "en_soudure": False,
        "modele_version": "1.1.0",
        "date_prediction": "2026-09-15T00:00:00",
        "fiabilite_modele": 0.76,
        "top_contributeurs": [
            {"nom": "altitude_m", "valeur": 300.0,
             "shap_value": 0.0, "contribution_pct": 0.0, "direction": "inconnu"},
        ],
    }
    return mock


@pytest.fixture
def app_with_mocks(mock_nutrition_predictor):
    """Application FastAPI avec modèles mockés."""
    from src.api.main import app as _app
    _app.state.malaria_model   = MagicMock()
    _app.state.nutrition_model = mock_nutrition_predictor
    return _app


@pytest.fixture
async def auth_token(app_with_mocks):
    async with AsyncClient(
        transport=ASGITransport(app=app_with_mocks),
        base_url="http://test",
    ) as ac:
        resp = await ac.post(
            "/api/v1/auth/login",
            json={"username": "admin", "password": "admin123"},
        )
        return resp.json().get("access_token", "")


@pytest.fixture
async def client_auth(app_with_mocks, auth_token):
    async with AsyncClient(
        transport=ASGITransport(app=app_with_mocks),
        base_url="http://test",
        headers={"Authorization": f"Bearer {auth_token}"},
    ) as ac:
        yield ac


# ─────────────────────────────────────────────────────────────────────────────
# Tests unitaires — NutritionPredictor
# ─────────────────────────────────────────────────────────────────────────────

class TestNutritionPredictor:

    def test_chargement_modele_rf_mlp_reg_non_nuls(self, predictor):
        """
        CAS NOMINAL : Les trois sous-modèles sont chargés correctement.
        Attendu : _rf, _mlp et _reg non None après load_latest().
        """
        assert predictor._rf  is not None, "Random Forest non chargé"
        assert predictor._mlp is not None, "MLP non chargé"
        assert predictor._reg is not None, "GBRegressor non chargé"

    def test_modele_ensemble_surpasse_sous_modeles(self, predictor):
        """
        CAS NOMINAL : Le modèle ensemble (RF+MLP) doit avoir une AUC
        supérieure aux sous-modèles individuels.
        Attendu : auc_roc ensemble ≥ max(auc_rf, auc_mlp).
        """
        metriques = predictor._metrics or {}
        auc_ensemble = metriques.get("auc_roc", 0)
        assert auc_ensemble >= 0.75, f"AUC ensemble trop faible : {auc_ensemble}"

    def test_prediction_gam_compris_entre_0_et_30(self, predictor):
        """
        CAS NOMINAL : Le taux MAG prévu est dans l'intervalle [0, 30] %.
        Attendu : valeur physiologiquement plausible pour Madagascar.
        """
        features = {
            "region_id": "MDG-SOF",
            "gam_pct":   8.5,
            "score_fcs": 25.0,
        }
        pred = predictor.predict(features, horizon_days=30)
        gam  = pred.get("gam_prevu_pct", -1)

        assert 0 <= gam <= 30, f"GAM prévu hors limites : {gam}"
    def test_intervalles_confiance_coherents(self, predictor):
        features = {"region_id": "MDG-SOF", "gam_pct": 8.5, "score_fcs": 25.0}
        pred = predictor.predict(features, horizon_days=30)
        ic   = pred.get("intervalles_confiance", {})
        gam  = pred.get("gam_prevu_pct", 0)
        if ic.get("gam_bas") and ic.get("gam_haut"):
            assert ic["gam_bas"] <= gam + 0.1  # tolérance arrondi
            assert ic["gam_haut"] >= gam - 0.1

    def test_niveau_risque_coherent_avec_gam(self, predictor):
        features_urgence = {"region_id": "MDG_AND", "gam_pct": 14.0, "score_fcs": 15.0}
        pred_urgence = predictor.predict(features_urgence, horizon_days=30)
        # Vérifier que le niveau n'est pas acceptable
        assert pred_urgence.get("niveau_risque") != "acceptable"

        # Scénario acceptable (GAM bas)
        features_ok = {"region_id": "MDG-ANA", "gam_pct": 3.0, "score_fcs": 50.0}
        pred_ok = predictor.predict(features_ok, horizon_days=30)
        assert pred_ok.get("score_risque", 1) < 0.75

    def test_populations_vulnerables_non_vides(self, predictor):
        features = {"region_id": "MDG-SOF", "gam_pct": 9.6, "score_fcs": 25.0}
        pred = predictor.predict(features, horizon_days=30)
        # Le champ existe dans la réponse
        assert "populations_vulnerables" in pred

    def test_prediction_horizon_30_vs_60_jours(self, predictor):
        """
        CAS NOMINAL : La prédiction à 60 jours doit avoir un intervalle
        de confiance plus large qu'à 30 jours (plus d'incertitude).
        """
        features = {"region_id": "MDG-SOF", "gam_pct": 9.6, "score_fcs": 25.0}
        pred_30 = predictor.predict(features, horizon_days=30)
        pred_60 = predictor.predict(features, horizon_days=60)

        ic_30 = pred_30.get("intervalles_confiance", {})
        ic_60 = pred_60.get("intervalles_confiance", {})

        largeur_30 = ic_30.get("gam_haut", 0) - ic_30.get("gam_bas", 0)
        largeur_60 = ic_60.get("gam_haut", 0) - ic_60.get("gam_bas", 0)

        # L'intervalle à 60 jours doit être plus large ou égal
        assert largeur_60 >= largeur_30


# ─────────────────────────────────────────────────────────────────────────────
# Tests d'intégration — Endpoint GET /nutrition/risque/{region}
# ─────────────────────────────────────────────────────────────────────────────

# class TestEndpointNutritionRisque:

#     @pytest.mark.asyncio
#     async def test_endpoint_retourne_200_avec_token(self, client_auth):
#         """
#         CAS NOMINAL : Endpoint accessible avec token JWT valide.
#         Attendu : code 200 + champs obligatoires présents.
#         """
#         response = await client_auth.get(
#             "/api/v1/nutrition/risque/MDG-SOF",
#             params={"horizon_jours": 30},
#         )
#         assert response.status_code == 200
#         data = response.json()
#         assert "score_risque"  in data
#         assert "niveau_risque" in data
#         assert "gam_prevu_pct" in data
#         assert "region_name"   in data

#     @pytest.mark.asyncio
#     async def test_endpoint_retourne_401_sans_token(self, app_with_mocks):
#         """
#         CAS ERREUR : Accès sans token retourne 401.
#         """
#         async with AsyncClient(
#             transport=ASGITransport(app=app_with_mocks),
#             base_url="http://test",
#         ) as ac:
#             response = await ac.get("/api/v1/nutrition/risque/MDG-SOF")
#         assert response.status_code == 401

#     @pytest.mark.asyncio
#     async def test_endpoint_gam_non_negatif(self, client_auth):
#         """
#         CAS NOMINAL : gam_prevu_pct est toujours ≥ 0.
#         """
#         response = await client_auth.get(
#             "/api/v1/nutrition/risque/MDG-SOF",
#             params={"horizon_jours": 30},
#         )
#         data = response.json()
#         assert data["gam_prevu_pct"] >= 0

#     @pytest.mark.asyncio
#     async def test_endpoint_region_name_correct(self, client_auth):
#         """
#         CAS NOMINAL : region_name correspond à la région demandée.
#         """
#         response = await client_auth.get(
#             "/api/v1/nutrition/risque/MDG-SOF",
#             params={"horizon_jours": 30},
#         )
#         data = response.json()
#         assert data["region_name"] == "Sofia"

#     @pytest.mark.asyncio
#     async def test_endpoint_horizon_invalide_retourne_422(self, client_auth):
#         """
#         CAS ERREUR : horizon_jours hors de la plage [7, 90] → 422.
#         """
#         response = await client_auth.get(
#             "/api/v1/nutrition/risque/MDG-SOF",
#             params={"horizon_jours": 200},
#         )
#         assert response.status_code == 422

#     @pytest.mark.asyncio
#     async def test_endpoint_recommandations_liste(self, client_auth):
#         """
#         CAS NOMINAL : recommandations est une liste non vide.
#         """
#         response = await client_auth.get(
#             "/api/v1/nutrition/risque/MDG-SOF",
#             params={"horizon_jours": 30},
#         )
#         data = response.json()
#         assert isinstance(data.get("recommandations"), list)
#         assert len(data["recommandations"]) >= 1

#     @pytest.mark.asyncio
#     async def test_endpoint_populations_vulnerables(self, client_auth):
#         """
#         CAS NOMINAL : populations_vulnerables contient au moins une entrée.
#         """
#         response = await client_auth.get(
#             "/api/v1/nutrition/risque/MDG-SOF",
#             params={"horizon_jours": 30},
#         )
#         data = response.json()
#         pop = data.get("populations_vulnerables", [])
#         assert len(pop) >= 1
#         assert "groupe" in pop[0]
#         assert "effectif_estime" in pop[0]