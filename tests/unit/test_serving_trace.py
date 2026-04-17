"""Serving wire trace salt (unique MLflow tr-* on Databricks model serving)."""

from backend.services.serving_trace import (
    TRACE_INPUT_SALT_KEY,
    append_serving_trace_salt_to_user_message,
    strip_driver_trace_nonce_from_question,
)


def test_append_serving_trace_salt_unique():
    a = append_serving_trace_salt_to_user_message("hello")
    b = append_serving_trace_salt_to_user_message("hello")
    assert a != b
    assert "hello" in a
    assert "[agentbench_wire_salt:" in a


def test_append_serving_trace_salt_empty_question():
    s = append_serving_trace_salt_to_user_message("")
    assert "[agentbench_wire_salt:" in s


def test_strip_driver_trace_nonce_prefix():
    raw = f"[{TRACE_INPUT_SALT_KEY}:aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee]\n\nQ?"
    assert strip_driver_trace_nonce_from_question(raw) == "Q?"


def test_strip_driver_trace_nonce_legacy_suffix():
    raw = f"Q?\n[{TRACE_INPUT_SALT_KEY}:aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee]"
    assert strip_driver_trace_nonce_from_question(raw) == "Q?"
