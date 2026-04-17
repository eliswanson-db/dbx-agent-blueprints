"""Databricks model-serving wire salting and driver-side MLflow ``tr-*`` uniqueness."""

from __future__ import annotations

import re
import uuid

TRACE_INPUT_SALT_KEY = "agentbenchTraceSalt"

# Prepend (preferred): some backends strip *suffix* metadata before hashing inputs → stable tr-*.
DRIVER_TRACE_PREFIX_RE = re.compile(
    rf"^\[{re.escape(TRACE_INPUT_SALT_KEY)}:[0-9a-f-]{{36}}\]\n\n"
)
# Legacy suffix form (still stripped for older rows / retries).
DRIVER_TRACE_SUFFIX_RE = re.compile(
    rf"\n\[{re.escape(TRACE_INPUT_SALT_KEY)}:[0-9a-f-]{{36}}\]\s*$"
)


def strip_driver_trace_nonce_from_question(q: str) -> str:
    """Remove driver trace nonce lines used only for MLflow ``tr-*`` uniqueness."""
    if not q:
        return q
    s = DRIVER_TRACE_PREFIX_RE.sub("", q)
    return DRIVER_TRACE_SUFFIX_RE.sub("", s)


def append_serving_trace_salt_to_user_message(question: str) -> str:
    """Append per-request marker; pair with ``client_request_id`` on ``serving_endpoints.query``."""
    q = question or ""
    return f"{q}\n\n[agentbench_wire_salt:{uuid.uuid4()}]"
