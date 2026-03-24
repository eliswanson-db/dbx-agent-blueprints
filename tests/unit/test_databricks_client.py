"""Tests for backend.services.databricks_client."""
import os
from unittest.mock import patch, MagicMock

from backend.services.databricks_client import execute_sql, fq, CATALOG, SCHEMA


class TestFqHelper:
    def test_default_catalog_schema(self):
        result = fq("trials")
        assert result == f"{CATALOG}.{SCHEMA}.trials"

    def test_formats_any_table(self):
        result = fq("adverse_events")
        assert result.endswith(".adverse_events")


class TestExecuteSQL:
    def _make_response(self, state, columns=None, rows=None, error=None):
        resp = MagicMock()
        resp.status.state = state
        resp.status.error = error
        resp.statement_id = "stmt-123"

        if columns and rows:
            col_objs = [MagicMock(name=c) for c in columns]
            for col_obj, col_name in zip(col_objs, columns):
                col_obj.name = col_name
            resp.manifest.schema.columns = col_objs
            resp.result.data_array = rows
        else:
            resp.manifest = None
            resp.result = None
        return resp

    @patch("backend.services.databricks_client.get_workspace_client")
    def test_successful_query(self, mock_gwc):
        mock_w = MagicMock()
        mock_gwc.return_value = mock_w

        from databricks.sdk.service.sql import StatementState
        StatementState.SUCCEEDED = "SUCCEEDED"
        StatementState.PENDING = "PENDING"
        StatementState.RUNNING = "RUNNING"

        resp = self._make_response(
            "SUCCEEDED",
            columns=["trial_id", "phase"],
            rows=[["NCT001", "Phase III"], ["NCT002", "Phase II"]],
        )
        mock_w.statement_execution.execute_statement.return_value = resp

        result = execute_sql("SELECT trial_id, phase FROM trials")
        assert len(result) == 2
        assert result[0] == {"trial_id": "NCT001", "phase": "Phase III"}
        assert result[1] == {"trial_id": "NCT002", "phase": "Phase II"}

    @patch("backend.services.databricks_client.get_workspace_client")
    def test_empty_result(self, mock_gwc):
        mock_w = MagicMock()
        mock_gwc.return_value = mock_w

        from databricks.sdk.service.sql import StatementState
        StatementState.SUCCEEDED = "SUCCEEDED"
        StatementState.PENDING = "PENDING"
        StatementState.RUNNING = "RUNNING"

        resp = self._make_response("SUCCEEDED")
        mock_w.statement_execution.execute_statement.return_value = resp

        result = execute_sql("SELECT 1 WHERE FALSE")
        assert result == []

    @patch("backend.services.databricks_client.get_workspace_client")
    def test_failed_query_raises(self, mock_gwc):
        mock_w = MagicMock()
        mock_gwc.return_value = mock_w

        from databricks.sdk.service.sql import StatementState
        StatementState.SUCCEEDED = "SUCCEEDED"
        StatementState.PENDING = "PENDING"
        StatementState.RUNNING = "RUNNING"

        resp = MagicMock()
        resp.status.state = "FAILED"
        resp.status.error = "Table not found"
        resp.statement_id = "stmt-456"
        mock_w.statement_execution.execute_statement.return_value = resp

        import pytest
        with pytest.raises(RuntimeError, match="SQL failed"):
            execute_sql("SELECT * FROM nonexistent")

    @patch("backend.services.databricks_client.get_workspace_client")
    def test_polls_pending_then_succeeds(self, mock_gwc):
        mock_w = MagicMock()
        mock_gwc.return_value = mock_w

        from databricks.sdk.service.sql import StatementState
        StatementState.SUCCEEDED = "SUCCEEDED"
        StatementState.PENDING = "PENDING"
        StatementState.RUNNING = "RUNNING"

        pending_resp = MagicMock()
        pending_resp.status.state = "PENDING"
        pending_resp.statement_id = "stmt-789"

        final_resp = self._make_response(
            "SUCCEEDED",
            columns=["cnt"],
            rows=[["42"]],
        )

        mock_w.statement_execution.execute_statement.return_value = pending_resp
        mock_w.statement_execution.get_statement.return_value = final_resp

        with patch("time.sleep"):
            result = execute_sql("SELECT COUNT(*)")
        assert result == [{"cnt": "42"}]
