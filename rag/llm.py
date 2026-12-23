"""Minimal LLM client for Ollama (default, local) or Groq (free tier)."""
import requests

from . import config


class LLMError(Exception):
    pass


def complete(system: str, user: str, schema: dict, backend: str | None = None) -> str:
    """Return the raw model output, which should be JSON matching `schema`."""
    backend = backend or config.LLM_BACKEND
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        if backend == "groq":
            if not config.GROQ_API_KEY:
                raise LLMError("GROQ_API_KEY is not set.")
            payload = {"model": config.GROQ_MODEL, "messages": messages, "temperature": 0,
                       "response_format": {"type": "json_object"},
                       "max_completion_tokens": config.GROQ_MAX_TOKENS}
            if "gpt-oss" in config.GROQ_MODEL:
                payload["reasoning_effort"] = "low"  # reasoning models are slower and costlier otherwise
            res = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {config.GROQ_API_KEY}"},
                json=payload,
                timeout=config.LLM_TIMEOUT)
            res.raise_for_status()
            return res.json()["choices"][0]["message"]["content"]

        res = requests.post(
            f"{config.OLLAMA_URL}/api/chat",
            json={"model": config.OLLAMA_MODEL, "messages": messages, "stream": False,
                  "format": schema, "think": False,
                  "options": {"temperature": 0, "seed": 7, "num_ctx": 6144, "num_predict": 700}},
            timeout=config.LLM_TIMEOUT)
        res.raise_for_status()
        return res.json()["message"]["content"]
    except requests.RequestException as exc:
        detail = ""
        body = getattr(getattr(exc, "response", None), "text", "")
        if body:
            detail = f" — {body[:200]}"  # the API's own reason (retired model, bad key, rate limit)
        raise LLMError(f"{backend} request failed: {exc}{detail}") from exc
    except (KeyError, ValueError) as exc:
        raise LLMError(f"{backend} returned an unexpected response.") from exc
