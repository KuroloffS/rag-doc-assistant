"""Optional Langfuse tracing: every answer becomes a trace with prompt, tokens and latency.

Turned on only when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set
(plus LANGFUSE_BASE_URL or LANGFUSE_HOST for a self-hosted or regional server).
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


def langfuse_callbacks() -> list:
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return []
    try:
        from langfuse.langchain import CallbackHandler

        return [CallbackHandler()]
    except Exception as error:  # tracing must never break the app
        logger.warning("Langfuse tracing disabled: %s", error)
        return []
