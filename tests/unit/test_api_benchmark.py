"""Tests for the /benchmark API router."""
from unittest.mock import patch, MagicMock

from fastapi.testclient import TestClient
from backend.main import api_app

client = TestClient(api_app)


def _noop_benchmark(*args, **kwargs):
    """Stub that replaces _run_benchmark_job so tests don't hit Databricks."""
    from backend.routers.benchmark import _jobs
    job_id = args[0] if args else kwargs.get("job_id", "")
    if job_id in _jobs:
        _jobs[job_id]["status"] = "completed"
        _jobs[job_id]["progress"] = 1.0


class TestBenchmarkRunEndpoint:
    @patch("backend.routers.benchmark._run_benchmark_job", side_effect=_noop_benchmark)
    def test_run_returns_queued(self, mock_job):
        response = client.post("/benchmark/run", json={
            "approaches": ["R01_prompt_stuffing", "R02_simple_rag"],
        })
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "queued"
        assert "job_id" in body
        assert len(body["job_id"]) > 0

    @patch("backend.routers.benchmark._run_benchmark_job", side_effect=_noop_benchmark)
    def test_run_with_dataset_version(self, mock_job):
        response = client.post("/benchmark/run", json={
            "approaches": ["R03_genie_tool"],
            "dataset_version": "v2",
        })
        assert response.status_code == 200
        assert response.json()["status"] == "queued"

    @patch("backend.routers.benchmark._run_benchmark_job", side_effect=_noop_benchmark)
    def test_run_with_tiers_filter(self, mock_job):
        response = client.post("/benchmark/run", json={
            "approaches": ["R01_prompt_stuffing"],
            "tiers": ["L1", "L2"],
        })
        assert response.status_code == 200

    @patch("backend.routers.benchmark._run_benchmark_job", side_effect=_noop_benchmark)
    def test_run_empty_approaches_still_accepted(self, mock_job):
        response = client.post("/benchmark/run", json={"approaches": []})
        assert response.status_code == 200

    def test_run_missing_approaches_returns_422(self):
        response = client.post("/benchmark/run", json={})
        assert response.status_code == 422


class TestBenchmarkStatusEndpoint:
    @patch("backend.routers.benchmark._run_benchmark_job", side_effect=_noop_benchmark)
    def test_status_for_known_job(self, mock_job):
        run_resp = client.post("/benchmark/run", json={
            "approaches": ["R01_prompt_stuffing"],
        })
        job_id = run_resp.json()["job_id"]

        status_resp = client.get(f"/benchmark/status/{job_id}")
        assert status_resp.status_code == 200
        assert status_resp.json()["job_id"] == job_id
        assert status_resp.json()["status"] in ("queued", "running", "completed")

    def test_status_for_unknown_job(self):
        response = client.get("/benchmark/status/nonexistent-id")
        assert response.status_code == 200
        assert response.json()["status"] == "not_found"


class TestBenchmarkResultsEndpoint:
    @patch("backend.routers.benchmark.get_benchmark_results")
    def test_get_all_results(self, mock_results):
        mock_results.return_value = [
            {"approach": "R01", "tier": "L1", "scorer": "Correctness", "score": 0.9, "run_id": "r1"},
            {"approach": "R02", "tier": "L1", "scorer": "Correctness", "score": 0.7, "run_id": "r1"},
        ]
        response = client.get("/benchmark/results")
        assert response.status_code == 200
        assert len(response.json()) == 2

    @patch("backend.routers.benchmark.get_benchmark_results")
    def test_filter_by_run_id(self, mock_results):
        mock_results.return_value = [
            {"approach": "R01", "tier": "L1", "scorer": "Correctness", "score": 0.9, "run_id": "r1"},
            {"approach": "R02", "tier": "L1", "scorer": "Correctness", "score": 0.7, "run_id": "r2"},
        ]
        response = client.get("/benchmark/results?run_id=r1")
        assert response.status_code == 200
        results = response.json()
        assert len(results) == 1
        assert results[0]["run_id"] == "r1"

    @patch("backend.routers.benchmark.get_benchmark_results")
    def test_empty_results(self, mock_results):
        mock_results.return_value = []
        response = client.get("/benchmark/results")
        assert response.status_code == 200
        assert response.json() == []
