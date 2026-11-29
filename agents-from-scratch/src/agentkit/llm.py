"""LLM clients. Agents only depend on `LLM.chat(messages) -> str`, so tests and the offline demo use a script.

No native function-calling API is used anywhere: tools are described in the prompt and called through tagged text,
which works with any chat model and shows what function calling really is.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol


class LLM(Protocol):
    def chat(self, messages: list[dict], **kwargs) -> str: ...


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


class GroqLLM:
    """Chat completions on Groq with back-off on rate limits."""

    def __init__(self, model: str | None = None, api_key: str | None = None, max_attempts: int = 6,
                 temperature: float = 0.0):
        from dotenv import load_dotenv
        from groq import Groq

        load_dotenv()  # reads GROQ_API_KEY from a .env file in the current folder or above, if there is one
        api_key = api_key or os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set: copy .env.example to .env and put your Groq key in it "
                               "(free key on https://console.groq.com/keys), or export GROQ_API_KEY.")
        self.client = Groq(api_key=api_key, timeout=60, max_retries=0)
        self.model = model or os.getenv("AGENT_LLM_MODEL", "qwen/qwen3.8-27b")
        self.max_attempts = max_attempts
        self.temperature = temperature
        self.usage = Usage()

    def chat(self, messages: list[dict], **kwargs) -> str:
        from groq import APIConnectionError, BadRequestError, InternalServerError, RateLimitError

        for attempt in range(self.max_attempts):
            try:
                t0 = time.perf_counter()
                response = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=self.temperature, **kwargs)
                self.usage.calls += 1
                self.usage.latency_ms += (time.perf_counter() - t0) * 1000
                if response.usage:
                    self.usage.prompt_tokens += response.usage.prompt_tokens
                    self.usage.completion_tokens += response.usage.completion_tokens
                return (response.choices[0].message.content or "").strip()
            except BadRequestError as exc:
                # gpt-oss on Groq: when the reply cannot be split into reasoning and answer, the API refuses it and
                # returns the raw text. That text is a malformed reply: hand it to the agent, which asks for a fix.
                body = getattr(exc, "body", None) or {}
                failed = (body.get("error", body) or {}).get("failed_generation") if isinstance(body, dict) else None
                if failed is None:
                    raise
                self.usage.calls += 1
                return f"<unparsed>{failed.strip()}</unparsed>"  # marked: never accepted as an answer
            except (RateLimitError, APIConnectionError, InternalServerError) as exc:
                if attempt == self.max_attempts - 1 or "per day" in str(exc):
                    raise
                retry_after = getattr(getattr(exc, "response", None), "headers", {}).get("retry-after")
                time.sleep(float(retry_after) if retry_after else 5 * (attempt + 1))
        raise RuntimeError("unreachable")


@dataclass
class ScriptedLLM:
    """Replays prepared replies in order, or computes them from the messages. Used by tests and the offline demo."""

    replies: list[str | Callable[[list[dict]], str]] = field(default_factory=list)
    seen: list[list[dict]] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)

    def chat(self, messages: list[dict], **kwargs) -> str:
        self.seen.append([dict(m) for m in messages])
        self.usage.calls += 1
        if not self.replies:
            raise RuntimeError("ScriptedLLM has no reply left")
        reply = self.replies.pop(0)
        return reply(messages) if callable(reply) else reply
