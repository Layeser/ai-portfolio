"""Chat models with tool calling. Default: Groq (hosted, fast). Alternative: any OpenAI-compatible server, e.g. vLLM
serving a local model with `--enable-auto-tool-choice --tool-call-parser hermes`."""

from __future__ import annotations

import os

DEFAULT = "openai/gpt-oss-20b"


def groq(model: str | None = None):
    from dotenv import load_dotenv
    from langchain_groq import ChatGroq

    load_dotenv()
    model = model or os.getenv("VOICEAGENT_MODEL", DEFAULT)
    kw = {"reasoning_effort": "low"} if model.startswith("openai/gpt-oss") else {"reasoning_format": "hidden"}
    return ChatGroq(model=model, temperature=0.0, max_tokens=1024, max_retries=6, **kw)


def openai_compatible(url: str = "http://localhost:8000/v1", model: str | None = None):
    import httpx
    from langchain_openai import ChatOpenAI

    model = model or httpx.get(f"{url}/models", timeout=10).json()["data"][0]["id"]
    return ChatOpenAI(base_url=url, api_key="EMPTY", model=model, temperature=0.0, max_tokens=512)


def default():
    return openai_compatible(os.environ["VOICEAGENT_LLM_URL"]) if os.getenv("VOICEAGENT_LLM_URL") else groq()
