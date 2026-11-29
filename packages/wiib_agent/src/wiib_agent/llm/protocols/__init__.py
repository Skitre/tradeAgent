"""Native async httpx wire protocol adapters (OpenAI, Responses, Anthropic, Gemini)."""

from wiib_agent.llm.protocols.anthropic import AnthropicProtocol
from wiib_agent.llm.protocols.base import (
    CallOptions,
    ProtocolAdapter,
    StreamState,
    for_openai_sdk,
    merge_stream_chunks,
    strip_base_url,
)
from wiib_agent.llm.protocols.gemini import GeminiProtocol
from wiib_agent.llm.protocols.openai import OpenAiProtocol
from wiib_agent.llm.protocols.responses import ResponsesProtocol

__all__ = [
    "AnthropicProtocol",
    "CallOptions",
    "GeminiProtocol",
    "OpenAiProtocol",
    "ProtocolAdapter",
    "ResponsesProtocol",
    "StreamState",
    "for_openai_sdk",
    "merge_stream_chunks",
    "strip_base_url",
]
