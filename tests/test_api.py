from fastapi.testclient import TestClient
import pytest
from sklearn.datasets import load_wine

from api.main import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def wine_payload(row: int = 0):
    wine = load_wine(as_frame=True)
    return wine.data.iloc[row].to_dict()


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_valid_prediction(client):
    response = client.post("/predict", json=wine_payload())
    assert response.status_code == 200
    body = response.json()
    assert body["classe"] in (0, 1, 2)
    assert 0 <= body["confiance"] <= 1
    assert body["version_modele"] == "1.0"


def test_reference_wine_is_classified(client):
    wine = load_wine(as_frame=True)
    payload = wine.data.iloc[0].to_dict()
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["classe"] == int(wine.target.iloc[0])


def test_missing_value_is_rejected(client):
    payload = wine_payload()
    payload.pop("proline")
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
