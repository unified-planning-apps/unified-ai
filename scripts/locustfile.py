"""Test de charge HealthShield (à placer dans ~/unicef/scripts/locustfile.py).  Version 3

Lancement (backend démarré, environnement virtuel activé) :
    export LOAD_USER_FIELD=username
    export LOAD_USER=admin
    export LOAD_PASSWORD='admin123'
    locust -f scripts/locustfile.py --headless -u 50 -r 5 -t 2m \
           --host http://localhost:8000 --csv scripts/resultats_locust

Le login est fait UNE seule fois au démarrage du test (le login est limité à 30 par
minute et par IP par le middleware de rate limiting). Les 50 utilisateurs partagent
ensuite le même jeton. Les pauses de 3 à 6 s gardent le débit total (environ 11 req/s)
sous la limite du rôle admin (1000 requêtes par minute).
"""
import os
import requests
from locust import HttpUser, task, between, events

LOGIN_URL = os.getenv("LOAD_LOGIN_URL", "/api/v1/auth/login")
USER_FIELD = os.getenv("LOAD_USER_FIELD", "username")
PASS_FIELD = os.getenv("LOAD_PASS_FIELD", "password")
USERNAME = os.getenv("LOAD_USER", "")
PASSWORD = os.getenv("LOAD_PASSWORD", "")
REGION = os.getenv("LOAD_REGION", "MDG-SOF")
TOKEN_FIELD = os.getenv("LOAD_TOKEN_FIELD", "access_token")

TOKEN = None


@events.test_start.add_listener
def obtenir_jeton(environment, **kwargs):
    """Un seul login pour tout le test (non compté dans les statistiques)."""
    global TOKEN
    url = environment.host.rstrip("/") + LOGIN_URL
    payload = {USER_FIELD: USERNAME, PASS_FIELD: PASSWORD}
    r = requests.post(url, json=payload, timeout=30)
    if r.status_code == 422:  # l'API attend peut-être un formulaire
        r = requests.post(url, data=payload, timeout=30)
    if r.status_code == 200 and TOKEN_FIELD in r.json():
        TOKEN = r.json()[TOKEN_FIELD]
        print("LOGIN OK")
    else:
        print("LOGIN ECHEC", r.status_code, r.text[:200])
        environment.runner.quit()


class HealthShieldUser(HttpUser):
    wait_time = between(3, 6)

    def on_start(self):
        if TOKEN:
            self.client.headers.update({"Authorization": f"Bearer {TOKEN}"})

    @task(5)
    def paludisme_region(self):
        self.client.get(f"/api/v1/paludisme/risque/{REGION}", name="GET /paludisme/risque/{region}")

    @task(3)
    def carte_risque(self):
        self.client.get("/api/v1/paludisme/carte-risque", name="GET /paludisme/carte-risque")

    @task(1)
    def nutrition_region(self):
        # Peut appeler OpenAI : à supprimer si vous ne voulez pas de coût ni de lenteur externe.
        self.client.get(f"/api/v1/nutrition/risque/{REGION}", name="GET /nutrition/risque/{region}")

    @task(2)
    def health(self):
        self.client.get("/health", name="GET /health")
