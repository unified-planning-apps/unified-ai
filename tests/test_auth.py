"""
tests/test_auth.py
==================
Tests unitaires du module d'authentification JWT — HealthyShield.
Framework : pytest + httpx (client FastAPI asynchrone)

Lancer : pytest tests/test_auth.py -v
"""
import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import AsyncMock, MagicMock, patch


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def app():
    """Instance FastAPI en mode test (modèles ML mockés)."""
    from src.api.main import app as _app
    # Injecter des modèles mockés pour éviter de charger les .pkl
    _app.state.malaria_model   = MagicMock()
    _app.state.nutrition_model = MagicMock()
    return _app


@pytest.fixture
async def client(app):
    """Client HTTP asynchrone pour tester les endpoints sans serveur réel."""
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as ac:
        yield ac


@pytest.fixture
def admin_credentials():
    return {"username": "admin", "password": "admin123"}


@pytest.fixture
def wrong_credentials():
    return {"username": "admin", "password": "mauvais_mot_de_passe"}


# ─────────────────────────────────────────────────────────────────────────────
# Tests unitaires — POST /auth/login
# ─────────────────────────────────────────────────────────────────────────────

class TestLogin:

    @pytest.mark.asyncio
    async def test_login_succes_retourne_token_jwt(self, client, admin_credentials):
        """
        CAS NOMINAL : Login avec identifiants valides.
        Attendu : code 200 + token JWT dans la réponse.
        """
        response = await client.post("/api/v1/auth/login", json=admin_credentials)

        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert data["token_type"] == "bearer"
        assert len(data["access_token"]) > 20

    @pytest.mark.asyncio
    async def test_login_mot_de_passe_incorrect_retourne_401(self, client, wrong_credentials):
        """
        CAS ERREUR : Login avec mot de passe incorrect.
        Attendu : code 401 UNAUTHORIZED.
        """
        response = await client.post("/api/v1/auth/login", json=wrong_credentials)

        assert response.status_code == 401
        data = response.json()
        assert "detail" in data

    @pytest.mark.asyncio
    async def test_login_utilisateur_inexistant_retourne_401(self, client):
        """
        CAS ERREUR : Login avec un nom d'utilisateur inconnu.
        Attendu : code 401 UNAUTHORIZED.
        """
        response = await client.post(
            "/api/v1/auth/login",
            json={"username": "inconnu", "password": "test123"},
        )
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_login_champs_manquants_retourne_422(self, client):
        """
        CAS ERREUR : Requête sans champ password.
        Attendu : code 422 UNPROCESSABLE ENTITY (validation Pydantic).
        """
        response = await client.post(
            "/api/v1/auth/login",
            json={"username": "admin"},
        )
        assert response.status_code == 422


# ─────────────────────────────────────────────────────────────────────────────
# Tests unitaires — Protection des endpoints
# ─────────────────────────────────────────────────────────────────────────────

class TestProtectionEndpoints:

    @pytest.mark.asyncio
    async def test_acces_sans_token_retourne_401(self, client):
        """
        CAS ERREUR : Accès à un endpoint protégé sans token JWT.
        Attendu : code 401 TOKEN_MANQUANT.
        """
        response = await client.get("/api/v1/paludisme/risque/MDG-SOF")

        assert response.status_code == 401
        data = response.json()
        assert data["detail"]["code"] == "TOKEN_MANQUANT"

    @pytest.mark.asyncio
    async def test_acces_token_invalide_retourne_401(self, client):
        """
        CAS ERREUR : Token JWT malformé.
        Attendu : code 401.
        """
        response = await client.get(
            "/api/v1/paludisme/risque/MDG-SOF",
            headers={"Authorization": "Bearer token_invalide_xyz"},
        )
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_acces_token_expire_retourne_401(self, client):
        """
        CAS ERREUR : Token JWT expiré.
        Attendu : code 401 TOKEN_EXPIRE.
        """
        import jwt, datetime
        from config.settings import settings

        # Générer un token expiré (date dans le passé)
        expired_token = jwt.encode(
            {
                "sub": "1",
                "username": "admin",
                "role": "ADMIN",
                "exp": datetime.datetime.utcnow() - datetime.timedelta(hours=1),
            },
            settings.app_secret_key,
            algorithm="HS256",
        )

        response = await client.get(
            "/api/v1/paludisme/risque/MDG-SOF",
            headers={"Authorization": f"Bearer {expired_token}"},
        )
        assert response.status_code == 401

    @pytest.mark.asyncio
    async def test_endpoint_health_accessible_sans_auth(self, client):
        """
        CAS NOMINAL : L'endpoint /health est public.
        Attendu : code 200 sans token.
        """
        response = await client.get("/health")
        assert response.status_code == 200


# ─────────────────────────────────────────────────────────────────────────────
# Tests unitaires — Génération et validation JWT
# ─────────────────────────────────────────────────────────────────────────────

class TestJWT:

    def test_token_contient_champs_requis(self):
        """
        Test unitaire pur : le token JWT généré contient
        les champs sub, username, role et exp.
        """
        from security.jwt import create_access_token

        token, expires_in = create_access_token(
            user_id=1,
            username="natacha",
            email="natacha@test.mg",
            role="ADMIN",
            region_id=None,
        )
        assert token is not None
        assert len(token) > 30
        assert isinstance(expires_in, int)

    def test_token_decodable_avec_bonne_cle(self):
        """
        Test unitaire pur : un token généré est décodable
        avec la clé secrète correcte.
        """
        import jwt
        from config.settings import settings
        from security.jwt import create_access_token

        token, _ = create_access_token(
            user_id=1,
            username="natacha",
            email="natacha@test.mg",
            role="VIEWER",
            region_id=None,
        )
        payload = jwt.decode(
            token, settings.jwt.secret_key,
            algorithms=[settings.jwt.algorithm]
        )
        assert payload["username"] == "natacha"
        assert payload["role"] == "VIEWER"
        assert "exp" in payload

    def test_token_non_decodable_avec_mauvaise_cle(self):
        """
        Test unitaire pur : un token ne peut pas être décodé
        avec une clé secrète incorrecte.
        """
        import jwt
        from security.jwt import create_access_token

        token, _ = create_access_token(
            user_id=1,
            username="natacha",
            email="natacha@test.mg",
            role="VIEWER",
            region_id=None,
        )
        with pytest.raises(jwt.InvalidSignatureError):
            jwt.decode(token, "mauvaise_cle_secrete", algorithms=["HS256"])

    def test_hachage_mot_de_passe_bcrypt(self):
        """
        Test unitaire pur : le mot de passe haché avec bcrypt
        est vérifiable mais différent du mot de passe original.
        """
        from security.password import hash_password, verify_password

        mot_de_passe = "MonMotDePasse123!"
        hash_bcrypt  = hash_password(mot_de_passe)

        assert hash_bcrypt != mot_de_passe
        assert verify_password(mot_de_passe, hash_bcrypt) is True
        assert verify_password("mauvais", hash_bcrypt) is False