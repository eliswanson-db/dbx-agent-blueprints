"""Tests for the /traces API router."""
from unittest.mock import patch, MagicMock

from fastapi.testclient import TestClient
from backend.main import api_app

client = TestClient(api_app)


class TestGetTraceDetail:
    @patch("backend.routers.traces._get_trace_detail")
    def test_found_trace(self, mock_get):
        mock_get.return_value = {
            "trace_id": "tr-123",
            "spans": [{"span_id": "s1", "name": "llm_call", "attributes": {}, "children": []}],
        }
        response = client.get("/traces/tr-123")
        assert response.status_code == 200
        assert response.json()["trace_id"] == "tr-123"

    @patch("backend.routers.traces._get_trace_detail")
    def test_not_found_returns_404(self, mock_get):
        mock_get.return_value = None
        response = client.get("/traces/nonexistent")
        assert response.status_code == 404
        assert "Trace not found" in response.json()["detail"]


class TestListTraces:
    @patch("backend.routers.traces.search_traces")
    def test_no_filters(self, mock_search):
        mock_search.return_value = [{"trace_id": "t-1"}, {"trace_id": "t-2"}]
        response = client.get("/traces")
        assert response.status_code == 200
        assert len(response.json()) == 2
        mock_search.assert_called_once_with(filter_string=None, max_results=100)

    @patch("backend.routers.traces.search_traces")
    def test_filter_by_approach(self, mock_search):
        mock_search.return_value = [{"trace_id": "t-1"}]
        response = client.get("/traces?approach=R01_prompt_stuffing")
        assert response.status_code == 200
        call_args = mock_search.call_args
        assert "tags.approach = 'R01_prompt_stuffing'" in call_args.kwargs["filter_string"]

    @patch("backend.routers.traces.search_traces")
    def test_filter_by_tier(self, mock_search):
        mock_search.return_value = []
        response = client.get("/traces?tier=L4")
        assert response.status_code == 200
        call_args = mock_search.call_args
        assert "tags.tier = 'L4'" in call_args.kwargs["filter_string"]

    @patch("backend.routers.traces.search_traces")
    def test_filter_by_status(self, mock_search):
        mock_search.return_value = []
        response = client.get("/traces?status=OK")
        assert response.status_code == 200
        call_args = mock_search.call_args
        assert "status = 'OK'" in call_args.kwargs["filter_string"]

    @patch("backend.routers.traces.search_traces")
    def test_combined_filters(self, mock_search):
        mock_search.return_value = []
        response = client.get("/traces?approach=R03_genie_tool&tier=L1&status=OK")
        assert response.status_code == 200
        call_args = mock_search.call_args
        fs = call_args.kwargs["filter_string"]
        assert "tags.approach = 'R03_genie_tool'" in fs
        assert "tags.tier = 'L1'" in fs
        assert "status = 'OK'" in fs

    @patch("backend.routers.traces.search_traces")
    def test_custom_max_results(self, mock_search):
        mock_search.return_value = []
        response = client.get("/traces?max_results=10")
        assert response.status_code == 200
        mock_search.assert_called_once_with(filter_string=None, max_results=10)
