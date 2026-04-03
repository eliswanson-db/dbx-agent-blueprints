"""Tests for backend.services.genie_client."""
from unittest.mock import patch, MagicMock

from backend.services.genie_client import ask_genie, extract_genie_answer


def _mock_start_conversation(attachments=None, status="COMPLETED"):
    """Helper to build mock objects for start_conversation + get_message."""
    conv = MagicMock()
    conv.conversation_id = "conv-1"
    conv.message_id = "msg-1"

    msg = MagicMock()
    msg.status = status
    msg.attachments = attachments or []
    msg.error = "error detail" if status == "FAILED" else None
    return conv, msg


class TestAskGenie:
    @patch("backend.services.genie_client.get_workspace_client")
    def test_completed_response(self, mock_gwc):
        mock_w = MagicMock()
        mock_gwc.return_value = mock_w

        text_att = MagicMock()
        text_att.text.content = "42 trials found"
        text_att.query = None
        conv, msg = _mock_start_conversation(attachments=[text_att])
        mock_w.genie.start_conversation.return_value = conv
        mock_w.genie.get_message.return_value = msg

        result = ask_genie("space-1", "How many trials?", timeout_seconds=10)
        assert result["status"] == "COMPLETED"
        assert result["answer"] == "42 trials found"

    @patch("backend.services.genie_client.get_workspace_client")
    def test_failed_response(self, mock_gwc):
        mock_w = MagicMock()
        mock_gwc.return_value = mock_w

        conv, msg = _mock_start_conversation(status="FAILED")
        mock_w.genie.start_conversation.return_value = conv
        mock_w.genie.get_message.return_value = msg

        result = ask_genie("space-1", "Bad question", timeout_seconds=10)
        assert result["status"] == "FAILED"

    @patch("time.sleep")
    @patch("time.time")
    @patch("backend.services.genie_client.get_workspace_client")
    def test_timeout(self, mock_gwc, mock_time, mock_sleep):
        mock_w = MagicMock()
        mock_gwc.return_value = mock_w

        conv, _ = _mock_start_conversation()
        mock_w.genie.start_conversation.return_value = conv

        pending = MagicMock()
        pending.status = "PENDING"
        mock_w.genie.get_message.return_value = pending

        mock_time.side_effect = [0.0, 0.0, 5.0, 10.0, 20.0, 70.0]

        result = ask_genie("space-1", "Slow question", timeout_seconds=60)
        assert result["status"] == "PENDING"
        assert "sql" in result

    @patch("backend.services.genie_client.get_workspace_client")
    def test_calls_start_conversation_with_space_id(self, mock_gwc):
        mock_w = MagicMock()
        mock_gwc.return_value = mock_w

        conv, msg = _mock_start_conversation()
        mock_w.genie.start_conversation.return_value = conv
        mock_w.genie.get_message.return_value = msg

        ask_genie("my-space-id", "test question")
        mock_w.genie.start_conversation.assert_called_once_with(
            space_id="my-space-id", content="test question"
        )


class TestExtractGenieAnswer:
    def test_returns_none_for_non_completed(self):
        assert extract_genie_answer({"status": "FAILED"}) is None
        assert extract_genie_answer({"status": "TIMEOUT"}) is None

    def test_extracts_answer_from_result(self):
        answer = extract_genie_answer({"status": "COMPLETED", "answer": "There are 42 trials"})
        assert answer == "There are 42 trials"

    def test_returns_none_for_empty_answer(self):
        answer = extract_genie_answer({"status": "COMPLETED", "answer": ""})
        assert answer is None

    def test_handles_none_result(self):
        answer = extract_genie_answer({"status": "COMPLETED"})
        assert answer is None
