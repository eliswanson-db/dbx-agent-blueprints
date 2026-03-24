"""Tests for backend.services.genie_client."""
from unittest.mock import patch, MagicMock

from backend.services.genie_client import ask_genie, extract_genie_answer


class TestAskGenie:
    @patch("backend.services.genie_client.get_workspace_client")
    def test_completed_response(self, mock_gwc):
        mock_w = MagicMock()
        mock_gwc.return_value = mock_w

        conv = MagicMock()
        conv.conversation_id = "conv-1"
        mock_w.genie.create_conversation.return_value = conv

        msg = MagicMock()
        msg.message_id = "msg-1"
        mock_w.genie.create_message.return_value = msg

        result_obj = MagicMock()
        result_obj.status = "COMPLETED"
        mock_w.genie.get_message.return_value = result_obj

        result = ask_genie("space-1", "How many trials?", timeout_seconds=10)
        assert result["status"] == "COMPLETED"
        assert result["result"] == result_obj

    @patch("backend.services.genie_client.get_workspace_client")
    def test_failed_response(self, mock_gwc):
        mock_w = MagicMock()
        mock_gwc.return_value = mock_w

        conv = MagicMock()
        conv.conversation_id = "conv-2"
        mock_w.genie.create_conversation.return_value = conv

        msg = MagicMock()
        msg.message_id = "msg-2"
        mock_w.genie.create_message.return_value = msg

        result_obj = MagicMock()
        result_obj.status = "FAILED"
        mock_w.genie.get_message.return_value = result_obj

        result = ask_genie("space-1", "Bad question", timeout_seconds=10)
        assert result["status"] == "FAILED"

    @patch("time.sleep")
    @patch("time.time")
    @patch("backend.services.genie_client.get_workspace_client")
    def test_timeout(self, mock_gwc, mock_time, mock_sleep):
        mock_w = MagicMock()
        mock_gwc.return_value = mock_w

        conv = MagicMock()
        conv.conversation_id = "conv-3"
        mock_w.genie.create_conversation.return_value = conv

        msg = MagicMock()
        msg.message_id = "msg-3"
        mock_w.genie.create_message.return_value = msg

        pending = MagicMock()
        pending.status = "PENDING"
        mock_w.genie.get_message.return_value = pending

        mock_time.side_effect = [0.0, 0.0, 5.0, 10.0, 20.0, 70.0]

        result = ask_genie("space-1", "Slow question", timeout_seconds=60)
        assert result["status"] == "TIMEOUT"

    @patch("backend.services.genie_client.get_workspace_client")
    def test_creates_conversation_with_space_id(self, mock_gwc):
        mock_w = MagicMock()
        mock_gwc.return_value = mock_w

        conv = MagicMock()
        conv.conversation_id = "conv-4"
        mock_w.genie.create_conversation.return_value = conv

        msg = MagicMock()
        msg.message_id = "msg-4"
        mock_w.genie.create_message.return_value = msg

        result_obj = MagicMock()
        result_obj.status = "COMPLETED"
        mock_w.genie.get_message.return_value = result_obj

        ask_genie("my-space-id", "test")
        mock_w.genie.create_conversation.assert_called_once_with(space_id="my-space-id")


class TestExtractGenieAnswer:
    def test_returns_none_for_non_completed(self):
        assert extract_genie_answer({"status": "FAILED"}) is None
        assert extract_genie_answer({"status": "TIMEOUT"}) is None

    def test_extracts_text_from_attachments(self):
        text_att = MagicMock()
        text_att.text.content = "There are 42 trials"

        result = MagicMock()
        result.attachments = [text_att]

        answer = extract_genie_answer({"status": "COMPLETED", "result": result})
        assert answer == "There are 42 trials"

    def test_falls_back_to_str(self):
        result = MagicMock(spec=[])  # no .attachments
        answer = extract_genie_answer({"status": "COMPLETED", "result": result})
        assert answer is not None  # falls back to str(result)

    def test_handles_empty_attachments(self):
        result = MagicMock()
        result.attachments = []
        answer = extract_genie_answer({"status": "COMPLETED", "result": result})
        assert answer is not None

    def test_handles_none_result(self):
        answer = extract_genie_answer({"status": "COMPLETED", "result": None})
        assert answer is None or answer == "None"
