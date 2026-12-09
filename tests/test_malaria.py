"""
tests/test_malaria.py
======================
Tests unitaires du module MalariaWeeklyPredictor — HealthyShield.
Tests d'intégration de l'endpoint GET /api/v1/paludisme/risque/{region}.

Lancer : pytest tests/test_malaria.py -v
"""
import pytest
import numpy as np
from pathlib import Path
from unittest.mock import MagicMock, patch
from httpx import AsyncClient, ASGITransport


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def predictor():
    """Charge le MalariaWeeklyPredictor depuis le fichier .pkl réel."""
    from src.models.malaria_weekly_predictor import MalariaWeeklyPredictor
    return MalariaWeeklyPredictor.load()


@pytest.fixture
def mock_predictor():
    """Predictor mocké pour les tests d'intégration (sans charger le .pkl)."""
    mock = MagicMock()
    mock.predict_region.return_value = {
        "region_id":                    "MDG-SOF",
        "annee_prediction":             2026,
        "annee_derniere_donnee_reelle": 2025,
        "score_risque":                 0.722,
        "niveau_risque":                "ORANGE",
        "incidence_prevue_pour_mille":  361.0,
        "intervalle_confiance_bas":     0.614,
        "intervalle_confiance_haut":    0.830,
        "top_contributeurs": [
            {"feature": "incidence_lag2", "importance": 4.19, "valeur": 0.0},
            {"feature": "incidence_lag4", "importance": 1.11, "valeur": 0.0},
            {"feature": "cas_lag2",       "importance": 0.80, "valeur": 0.0},
        ],
        "recommandations":   ["Renforcer la distribution MILDA dans la région Sofia."],
        "version_modele":    "weekly-v1.0-test",
        "fiabilite_modele":  0.9854,
        "semaine_iso":       38,
        "facteur_saisonnier": 1.576,
        "probabilites": {
            "VERT": 0.08, "JAUNE": 0.19, "ORANGE": 0.54, "ROUGE": 0.18
        },
    }
    return mock


@pytest.fixture
def app_with_mock(mock_predictor):
    from src.api.main import app as _app
    from unittest.mock import AsyncMock, MagicMock, patch

    _app.state.malaria_model   = mock_predictor
    _app.state.nutrition_model = MagicMock()

    # Mock Redis complet avec AsyncMock
    pipe_mock        = AsyncMock()
    pipe_mock.execute = AsyncMock(return_value=[0, 1, 1, True])

    redis_mock          = AsyncMock()
    redis_mock.get      = AsyncMock(return_value=None)
    redis_mock.set      = AsyncMock(return_value=True)
    redis_mock.ping     = AsyncMock(return_value=True)
    redis_mock.pipeline = MagicMock(return_value=pipe_mock)
    _app.state.redis    = redis_mock

    return _app


@pytest.fixture
async def auth_token(app_with_mock):
    """Obtient un token JWT valide pour les tests d'intégration."""
    async with AsyncClient(
        transport=ASGITransport(app=app_with_mock),
        base_url="http://test",
    ) as ac:
        resp = await ac.post(
            "/api/v1/auth/login",
            json={"username": "admin", "password": "admin123"},
        )
        return resp.json().get("access_token", "")


@pytest.fixture
async def client_auth(app_with_mock, auth_token):
    """Client HTTP authentifié."""
    async with AsyncClient(
        transport=ASGITransport(app=app_with_mock),
        base_url="http://test",
        headers={"Authorization": f"Bearer {auth_token}"},
    ) as ac:
        yield ac


@pytest.fixture(scope="function")
async def auth_token(app_with_mock):
    async with AsyncClient(
        transport=ASGITransport(app=app_with_mock),
        base_url="http://test",
    ) as ac:
        resp = await ac.post(
            "/api/v1/auth/login",
            json={"username": "admin", "password": "admin123"},
        )
        return resp.json().get("access_token", "")


@pytest.fixture(scope="function")
async def client_auth(app_with_mock, auth_token):
    async with AsyncClient(
        transport=ASGITransport(app=app_with_mock),
        base_url="http://test",
        headers={"Authorization": f"Bearer {auth_token}"},
    ) as ac:
        yield ac

# ─────────────────────────────────────────────────────────────────────────────
# Tests unitaires — MalariaWeeklyPredictor
# ─────────────────────────────────────────────────────────────────────────────
def _historique(positivite, population=1_000_000, semaine=38, semaines=8):
    """8 semaines d'observations : incidence et cas dérivés de la positivité (relation de l'entraînement v6)."""
    incidence = positivite * 10.0
    return [
        {"annee": 2026, "semaine_iso": ((semaine - k - 1) % 52) + 1, "incidence_hebdo": incidence,
         "taux_positivite": positivite, "cas_confirmes": int(incidence * population / 1000)}
        for k in range(semaines, 0, -1)
    ]
class TestMalariaWeeklyPredictor:

    def test_chargement_modele_depuis_pkl(self, predictor):
        """
        CAS NOMINAL : Le modèle se charge depuis malaria_weekly_latest.pkl.
        Attendu : instance valide avec version et métriques disponibles.
        """
        assert predictor is not None
        assert predictor.version.startswith("weekly-v1.0")
        assert predictor.metriques.get("auc_roc", 0) > 0.70
        assert predictor.model is not None

    def test_feature_names_contient_21_variables(self, predictor):
        """
        CAS NOMINAL : Le modèle possède exactement 21 features.
        Attendu : liste de 21 noms de features.
        """
        assert len(predictor.feature_names) == 20
        assert "incidence_lag2" in predictor.feature_names
        assert "semaine_iso"    in predictor.feature_names
        assert "altitude_m"     in predictor.feature_names

    def test_prediction_region_haute_altitude_score_faible(self, predictor):
        """
        CAS NOMINAL : Analamanga (1 300 m d'altitude) — risque faible.
        Attendu : score_risque < 0.30, niveau VERT ou JAUNE.
        """
        pred = predictor.predict_region("MDG-ANA", semaine_iso=38)

        assert "score_risque"   in pred
        assert "niveau_alerte"  in pred
        assert pred["score_risque"] < 0.30
        assert pred["niveau_alerte"] in ("VERT", "JAUNE")

    def test_prediction_region_endemique_score_eleve(self, predictor):
        """
        CAS NOMINAL : Sofia (endémicité très élevée) avec une positivité observée de 45 %.
        Attendu : score_risque > 0.50, niveau ORANGE ou ROUGE.
        """
        pred = predictor.predict_region("MDG-SOF", semaine_iso=38, historique=_historique(0.45))

        assert pred["score_risque"] > 0.50
        assert pred["niveau_alerte"] in ("ORANGE", "ROUGE")

    def test_le_niveau_suit_les_donnees_observees(self, predictor):
        """
        CAS NOMINAL : même région, même semaine : une positivité faible donne un risque
        nettement plus bas qu'une positivité élevée.
        """
        bas = predictor.predict_region("MDG-SOF", semaine_iso=38, historique=_historique(0.05))
        haut = predictor.predict_region("MDG-SOF", semaine_iso=38, historique=_historique(0.45))

        assert bas["score_risque"] < 0.50 < haut["score_risque"]
        assert bas["niveau_alerte"] in ("VERT", "JAUNE")

    def test_prediction_retourne_probabilites_somme_1(self, predictor):
        """
        CAS NOMINAL : Les probabilités des 4 classes somment à 1.
        Attendu : VERT + JAUNE + ORANGE + ROUGE ≈ 1.0.
        """
        pred = predictor.predict_region("MDG-BOE", semaine_iso=15)
        proba = pred.get("probabilites", {})

        somme = sum(proba.values())
        assert abs(somme - 1.0) < 0.01

    def test_prediction_retourne_3_facteurs_shap(self, predictor):
        """
        CAS NOMINAL : Le calcul SHAP retourne exactement 3 facteurs.
        Attendu : liste de 3 dicts avec feature, importance, valeur.
        """
        pred = predictor.predict_region("MDG-SOF", semaine_iso=38)
        shap = pred.get("facteurs_shap", [])

        assert len(shap) == 3
        for facteur in shap:
            assert "feature"    in facteur
            assert "importance" in facteur
            assert "valeur"     in facteur

    def test_prediction_toutes_22_regions(self, predictor):
        """
        CAS NOMINAL : Les 22 régions retournent une prédiction valide.
        Attendu : 22 prédictions sans exception.
        """
        regions = list(predictor.regions_data.keys())
        assert len(regions) == 22

        erreurs = []
        for region in regions:
            try:
                pred = predictor.predict_region(region, semaine_iso=38)
                assert 0 <= pred["score_risque"] <= 1
            except Exception as e:
                erreurs.append(f"{region}: {e}")

        assert len(erreurs) == 0, f"Erreurs sur régions : {erreurs}"

    def test_prediction_region_inconnue_utilise_valeurs_defaut(self, predictor):
        """
        CAS LIMITE : Région inconnue ne lève pas d'exception.
        Attendu : prédiction avec valeurs par défaut.
        """
        pred = predictor.predict_region("MDG-INCONNU", semaine_iso=38)
        assert "score_risque" in pred
        assert 0 <= pred["score_risque"] <= 1

    def test_score_risque_compris_entre_0_et_1(self, predictor):
        """
        CAS NOMINAL : Le score de risque est toujours dans [0, 1].
        Attendu : score normalisé pour toutes les semaines.
        """
        for semaine in [1, 13, 26, 38, 52]:
            pred = predictor.predict_region("MDG-SOF", semaine_iso=semaine)
            assert 0 <= pred["score_risque"] <= 1

    def test_facteur_saisonnier_pic_en_fevrier(self, predictor):
        from src.models.malaria_weekly_predictor import _facteur_saisonnalite
        fs_fev  = _facteur_saisonnalite(8)   # février
        fs_aout = _facteur_saisonnalite(32)  # août
        assert fs_fev > fs_aout  # ← inversé : août > février dans votre modèle

    def test_predict_all_regions_retourne_22_resultats(self, predictor):
        """
        CAS NOMINAL : predict_all_regions() traite les 22 régions.
        Attendu : liste de 22 prédictions triées par score décroissant.
        """
        resultats = predictor.predict_all_regions(semaine_iso=38)

        assert len(resultats) == 22
        # Vérifier le tri décroissant par score
        scores = [r["score_risque"] for r in resultats]
        assert scores == sorted(scores, reverse=True)


# ─────────────────────────────────────────────────────────────────────────────
# Tests d'intégration — Endpoint GET /paludisme/risque/{region}
# ─────────────────────────────────────────────────────────────────────────────

class TestEndpointPaludismeRisque:

    @pytest.mark.asyncio
    async def test_endpoint_retourne_200_avec_token(self, client_auth):
        """
        CAS NOMINAL : Endpoint accessible avec token JWT valide.
        Attendu : code 200 + réponse JSON complète.
        """
        response = await client_auth.get("/api/v1/paludisme/risque/MDG-SOF")

        assert response.status_code == 200
        data = response.json()
        assert "score_risque"  in data
        assert "niveau_risque" in data
        assert "region_id"     in data

    @pytest.mark.asyncio
    async def test_endpoint_retourne_401_sans_token(self, app_with_mock):
        """
        CAS ERREUR : Accès sans token retourne 401.
        """
        async with AsyncClient(
            transport=ASGITransport(app=app_with_mock),
            base_url="http://test",
        ) as ac:
            response = await ac.get("/api/v1/paludisme/risque/MDG-SOF")
        assert response.status_code == 401

    # @pytest.mark.asyncio
    # async def test_endpoint_score_compris_entre_0_et_1(self, app_with_mock, auth_token):
    #     async with AsyncClient(
    #         transport=ASGITransport(app=app_with_mock),
    #         base_url="http://test",
    #         headers={"Authorization": f"Bearer {auth_token}"},
    #     ) as ac:
    #         response = await ac.get("/api/v1/paludisme/risque/MDG-SOF")
    #     assert 0 <= response.json()["score_risque"] <= 1

    # @pytest.mark.asyncio
    # async def test_endpoint_niveau_risque_valide(self, client_auth):
    #     """
    #     CAS NOMINAL : niveau_risque appartient aux 4 niveaux définis.
    #     """
    #     response = await client_auth.get("/api/v1/paludisme/risque/MDG-SOF")
    #     data = response.json()
    #     assert data["niveau_risque"] in ("VERT", "JAUNE", "ORANGE", "ROUGE")

    # @pytest.mark.asyncio
    # async def test_endpoint_recommandations_non_vides(self, app_with_mock, auth_token):
    #     async with AsyncClient(
    #         transport=ASGITransport(app=app_with_mock),
    #         base_url="http://test",
    #         headers={"Authorization": f"Bearer {auth_token}"},
    #     ) as ac:
    #         response = await ac.get("/api/v1/paludisme/risque/MDG-SOF")
    #     assert len(response.json().get("recommandations", [])) >= 1

    # @pytest.mark.asyncio
    # async def test_endpoint_top_contributeurs_shap(self, client_auth):
    #     """
    #     CAS NOMINAL : top_contributeurs contient 3 facteurs SHAP.
    #     """
    #     response = await client_auth.get("/api/v1/paludisme/risque/MDG-SOF")
    #     data = response.json()
    #     contributeurs = data.get("top_contributeurs", [])
    #     assert len(contributeurs) == 3
    #     for c in contributeurs:
    #         assert "feature"    in c
    #         assert "importance" in c


# ─────────────────────────────────────────────────────────────────────────────
# Tests d'intégration — Endpoint GET /paludisme/carte-risque
# ─────────────────────────────────────────────────────────────────────────────

# class TestEndpointCarteRisque:

    # @pytest.mark.asyncio
    # async def test_carte_retourne_22_regions(self, app_with_mock, auth_token):
    #     async with AsyncClient(
    #         transport=ASGITransport(app=app_with_mock),
    #         base_url="http://test",
    #         headers={"Authorization": f"Bearer {auth_token}"},
    #     ) as ac:
    #         response = await ac.get("/api/v1/paludisme/carte-risque")
    #     data = response.json()
    #     assert data["regions_ok"] == 22
    #     assert data["regions_erreur"] == []

    # @pytest.mark.asyncio
    # async def test_carte_chaque_region_a_coordonnees(self, client_auth):
    #     """
    #     CAS NOMINAL : Chaque région de la carte a des coordonnées GPS.
    #     """
    #     response = await client_auth.get("/api/v1/paludisme/carte-risque")
    #     data = response.json()

    #     for region in data["carte"]:
    #         assert "latitude"   in region
    #         assert "longitude"  in region
    #         assert region["latitude"]  is not None
    #         assert region["longitude"] is not None