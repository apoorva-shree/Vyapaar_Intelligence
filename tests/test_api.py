from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_unknown_product_returns_404():
    assert client.get("/forecast/NO_STORE/NO_ITEM").status_code == 404


def test_reorder_respects_limit():
    response = client.get("/reorder", params={"limit": 3})
    assert response.status_code == 200
    assert len(response.json()["items"]) <= 3