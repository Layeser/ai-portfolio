"""Chat models. Default: a model served locally by vLLM (OpenAI-compatible API); Groq as an alternative."""

from __future__ import annotations

import os


def vllm(model: str | None = None, url: str | None = None, temperature: float = 0.0, max_tokens: int = 300):
    """The model vLLM is serving (VLLM_URL, default http://localhost:8000/v1); its name is read from the server."""
    import httpx
    from langchain_openai import ChatOpenAI

    url = url or os.getenv("VLLM_URL", "http://localhost:8000/v1")
    if model is None:
        try:
            model = httpx.get(f"{url}/models", timeout=10).json()["data"][0]["id"]
        except httpx.HTTPError as exc:
            raise SystemExit(f"vLLM is not ready at {url} ({type(exc).__name__}). Start it with `make llm` "
                             "(it waits until the model is loaded, 1 to 2 minutes) or check `docker compose logs vllm`.")
    return ChatOpenAI(base_url=url, api_key="EMPTY", model=model, temperature=temperature, max_tokens=max_tokens,
                      timeout=120, max_retries=2)


def groq(model: str = "qwen/qwen3.8-27b", temperature: float = 0.0):
    from dotenv import load_dotenv
    from langchain_groq import ChatGroq

    load_dotenv()
    return ChatGroq(model=model, temperature=temperature, max_retries=6, reasoning_format="hidden", max_tokens=600)
