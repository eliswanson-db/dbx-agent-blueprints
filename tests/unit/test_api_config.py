from fastapi.testclient import TestClient
from backend.main import api_app

client = TestClient(api_app)


def test_mlflow_config_returns_shape():
    r = client.get("/config/mlflow")
    assert r.status_code == 200
    body = r.json()
    assert "default_experiment_path" in body
    assert "experiments_base" in body
