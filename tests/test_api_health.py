from fastapi.testclient import TestClient

from src.api import app


def test_health_endpoint_smoke():
    client = TestClient(app)

    response = client.get("/api/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "active"
    assert "components" in payload
    assert "cache_entries" in payload["components"]
