"""Tests for the /chat API router."""
from unittest.mock import patch, MagicMock

import pytest
from fastapi.testclient import TestClient
from backend.main import api_app

client = TestClient(api_app)


class TestChatEndpoint:
    @patch("backend.routers.chat.get_workspace_client")
    @patch("backend.routers.chat.get_endpoint_name")
    def test_successful_chat(self, mock_ep, mock_gwc):
        mock_ep.return_value = "agentbench-r01-prompt-stuffing"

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

    @patch("backend.routers.chat.get_endpoint_name")
    def test_unknown_approach_returns_404(self, mock_ep):
        mock_ep.return_value = None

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
    @patch("backend.routers.chat.get_endpoint_name")
    def test_empty_choices_returns_empty_answer(self, mock_ep, mock_gwc):
        mock_ep.return_value = "agentbench-r02-simple-rag"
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
    @patch("backend.routers.chat.get_endpoint_name")
    def test_context_hint_accepted(self, mock_ep, mock_gwc):
        mock_ep.return_value = "agentbench-r04-genie-plus-rag"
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
            "approach": "R04_genie_plus_rag",
            "context_hint": "Focus on NSCLC trials",
        })
        assert response.status_code == 200
