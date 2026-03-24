"""Tests for backend.services.mlflow_client."""
from unittest.mock import patch, MagicMock
import mlflow

from backend.services.mlflow_client import get_trace_detail, search_traces, get_benchmark_results


class TestGetTraceDetail:
    @patch("backend.services.mlflow_client.mlflow")
    def test_returns_structured_dict_when_found(self, mock_mlflow):
        trace_obj = MagicMock()
        trace_obj.to_dict.return_value = {
            "data": {"spans": [
                {"context": {"span_id": "s1"}, "name": "root", "parent_id": None, "attributes": {}},
                {"context": {"span_id": "s2"}, "name": "child", "parent_id": "s1", "attributes": {}},
            ]}
        }
        mock_mlflow.get_trace.return_value = trace_obj

        result = get_trace_detail("t-1")
        assert result["trace_id"] == "t-1"
        assert len(result["spans"]) == 1
        assert result["spans"][0]["name"] == "root"
        assert len(result["spans"][0]["children"]) == 1
        assert result["spans"][0]["children"][0]["name"] == "child"
        mock_mlflow.get_trace.assert_called_once_with("t-1")

    @patch("backend.services.mlflow_client.mlflow")
    def test_returns_none_when_not_found(self, mock_mlflow):
        mock_mlflow.get_trace.return_value = None
        assert get_trace_detail("nonexistent") is None


class TestSearchTraces:
    @patch("backend.services.mlflow_client.mlflow")
    def test_returns_empty_for_missing_experiment(self, mock_mlflow):
        mock_mlflow.get_experiment_by_name.return_value = None
        result = search_traces(experiment_name="/nonexistent")
        assert result == []

    @patch("backend.services.mlflow_client.mlflow")
    def test_searches_with_filter_and_normalizes(self, mock_mlflow):
        exp = MagicMock()
        exp.experiment_id = "exp-123"
        mock_mlflow.get_experiment_by_name.return_value = exp

        df = MagicMock()
        df.to_dict.return_value = [
            {"request_id": "t-1", "timestamp_ms": 1000, "execution_time_ms": 200, "status": "OK"},
            {"request_id": "t-2", "timestamp_ms": 2000, "execution_time_ms": 300, "status": "OK"},
        ]
        mock_mlflow.search_traces.return_value = df

        result = search_traces(filter_string="tags.approach = 'R01'", max_results=50)
        assert len(result) == 2
        assert result[0]["trace_id"] == "t-1"
        assert result[0]["start_time_ms"] == 1000
        assert result[0]["duration_ms"] == 200
        assert result[1]["trace_id"] == "t-2"
        mock_mlflow.search_traces.assert_called_once_with(
            experiment_ids=["exp-123"],
            filter_string="tags.approach = 'R01'",
            max_results=50,
        )

    @patch("backend.services.mlflow_client.mlflow")
    def test_uses_default_experiment(self, mock_mlflow):
        mock_mlflow.get_experiment_by_name.return_value = None
        search_traces()
        mock_mlflow.get_experiment_by_name.assert_called_once_with("/Shared/agentbench/traces")


class TestGetBenchmarkResults:
    @patch("backend.services.databricks_client.execute_sql")
    @patch("backend.services.mlflow_client.CATALOG", "agentbench")
    def test_calls_execute_sql_with_correct_table(self, mock_sql):
        mock_sql.return_value = [{"approach": "R01", "score": 0.85}]
        result = get_benchmark_results()
        assert len(result) == 1
        mock_sql.assert_called_once()
        call_sql = mock_sql.call_args[0][0]
        assert "agentbench.evals.benchmark_results" in call_sql
        assert "ORDER BY approach, tier" in call_sql
