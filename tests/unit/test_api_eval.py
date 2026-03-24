"""Tests for the /eval API router."""
from unittest.mock import patch

from fastapi.testclient import TestClient
from backend.main import api_app

client = TestClient(api_app)

SAMPLE_EVAL_ROWS = [
    {
        "question_id": "L1_001",
        "question": "How many Phase III NSCLC trials are recruiting?",
        "tier": "L1",
        "expected_facts": '["count","Phase III","NSCLC","Recruiting"]',
        "ground_truth_sql": "SELECT COUNT(*) FROM agentbench.clinical_trials.trials WHERE phase='Phase III'",
        "source_tables": '["trials"]',
        "difficulty_notes": "Single table lookup",
    },
    {
        "question_id": "L4_001",
        "question": "For trials with >15% screen failure in EU, what amendments changed eligibility?",
        "tier": "L4",
        "expected_facts": '["screen failure","eligibility","amendments"]',
        "ground_truth_sql": None,
        "source_tables": '["site_performance","protocol_amendments"]',
        "difficulty_notes": "Requires SQL + RAG",
    },
]


class TestEvalDatasetEndpoint:
    @patch("backend.routers.eval_dataset.execute_sql")
    def test_get_all(self, mock_sql):
        mock_sql.return_value = SAMPLE_EVAL_ROWS
        response = client.get("/eval/dataset")
        assert response.status_code == 200
        assert len(response.json()) == 2

    @patch("backend.routers.eval_dataset.execute_sql")
    def test_filter_by_tier(self, mock_sql):
        mock_sql.return_value = [SAMPLE_EVAL_ROWS[0]]
        response = client.get("/eval/dataset?tier=L1")
        assert response.status_code == 200
        call_sql = mock_sql.call_args[0][0]
        assert "tier = 'L1'" in call_sql

    def test_invalid_tier_returns_400(self):
        response = client.get("/eval/dataset?tier=easy")
        assert response.status_code == 400
        assert "Invalid tier" in response.json()["detail"]

    @patch("backend.routers.eval_dataset.execute_sql")
    def test_custom_limit(self, mock_sql):
        mock_sql.return_value = []
        response = client.get("/eval/dataset?limit=10")
        assert response.status_code == 200
        call_sql = mock_sql.call_args[0][0]
        assert "LIMIT 10" in call_sql

    @patch("backend.routers.eval_dataset.execute_sql")
    def test_default_limit_200(self, mock_sql):
        mock_sql.return_value = []
        response = client.get("/eval/dataset")
        call_sql = mock_sql.call_args[0][0]
        assert "LIMIT 200" in call_sql

    @patch("backend.routers.eval_dataset.execute_sql")
    def test_queries_correct_table(self, mock_sql):
        mock_sql.return_value = []
        response = client.get("/eval/dataset")
        call_sql = mock_sql.call_args[0][0]
        assert "eval_dataset_v1" in call_sql
        assert "ORDER BY question_id" in call_sql


class TestEvalScoresEndpoint:
    @patch("backend.routers.eval_dataset.execute_sql")
    def test_get_all_scores(self, mock_sql):
        mock_sql.return_value = [
            {"approach": "R01", "tier": "L1", "scorer": "Correctness", "score": "0.9"},
        ]
        response = client.get("/eval/scores")
        assert response.status_code == 200
        assert len(response.json()) == 1

    @patch("backend.routers.eval_dataset.execute_sql")
    def test_filter_by_approach(self, mock_sql):
        mock_sql.return_value = []
        response = client.get("/eval/scores?approach=R01_prompt_stuffing")
        call_sql = mock_sql.call_args[0][0]
        assert "approach = 'R01_prompt_stuffing'" in call_sql

    def test_invalid_approach_returns_400(self):
        response = client.get("/eval/scores?approach='; DROP TABLE--")
        assert response.status_code == 400
        assert "Invalid approach" in response.json()["detail"]

    @patch("backend.routers.eval_dataset.execute_sql")
    def test_filter_by_tier(self, mock_sql):
        mock_sql.return_value = []
        response = client.get("/eval/scores?tier=L4")
        call_sql = mock_sql.call_args[0][0]
        assert "tier = 'L4'" in call_sql

    def test_invalid_tier_in_scores_returns_400(self):
        response = client.get("/eval/scores?tier=hard")
        assert response.status_code == 400

    @patch("backend.routers.eval_dataset.execute_sql")
    def test_combined_filters(self, mock_sql):
        mock_sql.return_value = []
        response = client.get("/eval/scores?approach=R02_simple_rag&tier=L3")
        call_sql = mock_sql.call_args[0][0]
        assert "approach = 'R02_simple_rag'" in call_sql
        assert "tier = 'L3'" in call_sql

    @patch("backend.routers.eval_dataset.execute_sql")
    def test_queries_benchmark_results_table(self, mock_sql):
        mock_sql.return_value = []
        response = client.get("/eval/scores")
        call_sql = mock_sql.call_args[0][0]
        assert "benchmark_results" in call_sql
        assert "ORDER BY approach, tier, scorer" in call_sql
