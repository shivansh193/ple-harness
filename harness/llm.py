"""Unified LLM streaming client (Chat Completions + Responses), loop guards, and remedies."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, List, Optional

from openai import AsyncOpenAI
import openai

logger = logging.getLogger(__name__)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class ChatResult:
    text: Optional[str]
    tool_calls: List[ToolCall]
    input_tokens: int
    output_tokens: int
    stop_reason: str


class LLMClient:
    def __init__(self, model: str, base_url: str, api_key: str, max_output_tokens: int = 32000):
        self.model = model
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key)
        self.max_output_tokens = max_output_tokens
        self._input_tokens = 0
        self._output_tokens = 0

    @classmethod
    def from_env(cls) -> "LLMClient | StubLLMClient":
        api_key = os.environ.get("MODEL_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            return StubLLMClient()
        base_url = os.environ.get(
            "MODEL_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta/openai/",
        )
        model = os.environ.get("MODEL_NAME", "gemini-4-neon")
        return cls(model=model, base_url=base_url, api_key=api_key)

    async def chat(
        self,
        messages: list,
        tools: Optional[list] = None,
        system: Optional[str] = None,
    ) -> ChatResult:
        """Send a chat request with retry on transient errors.

        Prepends system as the first user message when provided.
        Retries on HTTP 429, 500, 502, 503 up to 5 times with exponential backoff.
        """
        full_messages = list(messages)
        if system:
            full_messages = [{"role": "system", "content": system}] + full_messages

        full_messages = compact_messages(full_messages)

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": full_messages,
            "max_tokens": self.max_output_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        retryable_statuses = {429, 500, 502, 503}
        max_retries = 5
        base_delay = 1.0

        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                response = await self.client.chat.completions.create(**kwargs)

                usage = getattr(response, "usage", None)
                input_tokens = getattr(usage, "prompt_tokens", 0) or 0
                output_tokens = getattr(usage, "completion_tokens", 0) or 0
                self._input_tokens += input_tokens
                self._output_tokens += output_tokens

                choice = response.choices[0] if response.choices else None
                finish_reason = getattr(choice, "finish_reason", None) or "stop"

                # Map finish_reason to stop_reason
                stop_reason_map = {
                    "stop": "stop",
                    "length": "max_tokens",
                    "tool_calls": "tool_calls",
                    "content_filter": "content_filter",
                    "function_call": "tool_calls",
                }
                stop_reason = stop_reason_map.get(finish_reason, finish_reason or "stop")

                message = getattr(choice, "message", None)
                text: Optional[str] = None
                if message:
                    text = getattr(message, "content", None)

                tool_calls: List[ToolCall] = []
                raw_tool_calls = getattr(message, "tool_calls", None) if message else None
                if raw_tool_calls:
                    for tc in raw_tool_calls:
                        tc_id = getattr(tc, "id", "") or ""
                        func = getattr(tc, "function", None)
                        tc_name = getattr(func, "name", "") or "" if func else ""
                        tc_args_str = getattr(func, "arguments", "{}") or "{}" if func else "{}"
                        try:
                            tc_args = json.loads(tc_args_str)
                            if not isinstance(tc_args, dict):
                                tc_args = {}
                        except (json.JSONDecodeError, ValueError):
                            tc_args = {}
                        tool_calls.append(ToolCall(id=tc_id, name=tc_name, arguments=tc_args))

                return ChatResult(
                    text=text,
                    tool_calls=tool_calls,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    stop_reason=stop_reason,
                )

            except openai.RateLimitError as exc:
                last_exc = exc
                if attempt >= max_retries:
                    raise
                delay = base_delay * (2 ** attempt)
                logger.warning("Rate limit hit (attempt %d/%d), retrying in %.1fs", attempt + 1, max_retries, delay)
                await asyncio.sleep(delay)

            except openai.APIStatusError as exc:
                last_exc = exc
                status = getattr(exc, "status_code", None)
                if status not in retryable_statuses or attempt >= max_retries:
                    raise
                delay = base_delay * (2 ** attempt)
                logger.warning(
                    "HTTP %s error (attempt %d/%d), retrying in %.1fs",
                    status, attempt + 1, max_retries, delay,
                )
                await asyncio.sleep(delay)

            except (ConnectionError, OSError) as exc:
                last_exc = exc
                if attempt >= max_retries:
                    raise
                delay = base_delay * (2 ** attempt)
                logger.warning(
                    "Connection error (attempt %d/%d), retrying in %.1fs: %s",
                    attempt + 1, max_retries, delay, exc,
                )
                await asyncio.sleep(delay)

        # Should not reach here, but satisfy type checker
        raise RuntimeError("chat failed after retries") from last_exc

    def total_tokens(self) -> int:
        return self._input_tokens + self._output_tokens

    def estimated_cost_usd(self) -> float:
        return self._input_tokens * 0.35 / 1_000_000 + self._output_tokens * 1.05 / 1_000_000


class StubLLMClient:
    def __init__(self) -> None:
        self._turn = 0

    @classmethod
    def from_env(cls) -> "StubLLMClient":
        return cls()

    async def chat(
        self,
        messages: list,
        tools: Optional[list] = None,
        system: Optional[str] = None,
    ) -> ChatResult:
        self._turn += 1
        if self._turn == 1:
            return ChatResult(
                text=None,
                tool_calls=[ToolCall(id="t1", name="bash", arguments={"command": "ls /workspace"})],
                input_tokens=100,
                output_tokens=20,
                stop_reason="tool_calls",
            )
        if self._turn == 2:
            return ChatResult(
                text=None,
                tool_calls=[ToolCall(id="t2", name="check_deliverables", arguments={})],
                input_tokens=200,
                output_tokens=20,
                stop_reason="tool_calls",
            )
        return ChatResult(
            text="Done.",
            tool_calls=[],
            input_tokens=50,
            output_tokens=5,
            stop_reason="stop",
        )

    def total_tokens(self) -> int:
        return 0

    def estimated_cost_usd(self) -> float:
        return 0.0


def _estimate_tokens(messages: list) -> int:
    """Rough token estimate: ~4 characters per token for all message content."""
    total_chars = 0
    for msg in messages:
        content = msg.get("content") or ""
        if isinstance(content, str):
            total_chars += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    total_chars += len(part.get("text", ""))
        # Add overhead per message for role + formatting tokens
        total_chars += 20
    return total_chars // 4


def compact_messages(messages: list, max_tokens: int = 120000) -> list:
    """Compact messages when estimated token count exceeds max_tokens or message count exceeds 27.

    Keeps the first 2 messages (system context + first user turn) and the last 25 messages,
    inserting a compaction notice in between.
    """
    if len(messages) <= 27 and _estimate_tokens(messages) <= max_tokens:
        return messages
    head = messages[:2]
    tail = messages[-25:]
    notice = {
        "role": "user",
        "content": (
            "[Context compacted: older messages omitted to stay within token limits. "
            "Continue from current state.]"
        ),
    }
    return head + [notice] + tail
