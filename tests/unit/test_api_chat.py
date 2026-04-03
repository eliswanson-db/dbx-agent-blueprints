"""Tests for the /chat API router."""
from unittest.mock import patch, MagicMock

import pytest
from fastapi.testclient import TestClient
from backend.main import api_app

client = TestClient(api_app)


class TestChatEndpoint:
    @patch("backend.routers.chat.get_workspace_client")
    def test_successful_chat(self, mock_gwc):
        mock_w = MagicMock()
        mock_gwc.return_value = mock_w

        choice = MagicMock()
        choice.message.content = "There are 12 Phase III trials recruiting."
        resp_obj = MagicMock()
        resp_obj.choices = [choice]
        resp_obj.databricks_output = {"trace": {"trace_id": "tr-abc"}}
        mock_w.serving_endpoints.query.return_value = resp_obj

        response = client.post("/chat", json={
            "question": "How many Phase III trials are recruiting?",
            "approach": "R01_prompt_stuffing",
        })

        assert response.status_code == 200
        body = response.json()
        assert body["approach"] == "R01_prompt_stuffing"
        assert "12" in body["answer"]
        assert body["latency_ms"] is not None
        assert body["latency_ms"] > 0

    def test_unknown_approach_returns_404(self):
        response = client.post("/chat", json={
            "question": "test?",
            "approach": "nonexistent_approach",
        })
        assert response.status_code == 404
        assert "Unknown approach" in response.json()["detail"]

    def test_missing_question_returns_422(self):
        response = client.post("/chat", json={"approach": "R01_prompt_stuffing"})
        assert response.status_code == 422

    def test_missing_approach_returns_422(self):
        response = client.post("/chat", json={"question": "test?"})
        assert response.status_code == 422

    @patch("backend.routers.chat.get_workspace_client")
    def test_empty_choices_returns_empty_answer(self, mock_gwc):
        mock_w = MagicMock()
        mock_gwc.return_value = mock_w

        resp_obj = MagicMock()
        resp_obj.choices = []
        resp_obj.databricks_output = {}
        mock_w.serving_endpoints.query.return_value = resp_obj

        response = client.post("/chat", json={
            "question": "test?",
            "approach": "R02_simple_rag",
        })
        assert response.status_code == 200
        assert response.json()["answer"] == ""

    @patch("backend.routers.chat.get_workspace_client")
    def test_context_hint_accepted(self, mock_gwc):
        mock_w = MagicMock()
        mock_gwc.return_value = mock_w

        choice = MagicMock()
        choice.message.content = "answer"
        resp_obj = MagicMock()
        resp_obj.choices = [choice]
        resp_obj.databricks_output = {}
        mock_w.serving_endpoints.query.return_value = resp_obj

        response = client.post("/chat", json={
            "question": "test?",
            "approach": "R01_prompt_stuffing",
            "context_hint": "Focus on NSCLC trials",
        })
        assert response.status_code == 200

    def test_undeployed_approach_returns_400(self):
        response = client.post("/chat", json={
            "question": "test?",
            "approach": "R04_genie_plus_rag",
        })
        assert response.status_code == 400
        assert "not deployed" in response.json()["detail"]
