"""
Thin LLM wrapper. Supports two backends, selected by environment variables:

  FreeLLMAPI (recommended — stacks 16 free-tier providers with auto-failover):
    FREELLMAPI_KEY=freellmapi-...   (required)
    FREELLMAPI_URL=http://localhost:3001/v1  (default)
    FREELLMAPI_MODEL=auto           (default; or any specific model name)

  Groq (original backend, fallback when FREELLMAPI_KEY is not set):
    GROQ_API_KEY=gsk_...            (required)
"""

import os
import json
import time
from openai import OpenAI

DEFAULT_MODEL = "llama-3.3-70b-versatile"

_client = None
_default_model = None


def get_client() -> OpenAI:
    global _client, _default_model
    if _client is not None:
        return _client

    freellmapi_key = os.environ.get("FREELLMAPI_KEY")
    if freellmapi_key:
        base_url = os.environ.get("FREELLMAPI_URL", "http://localhost:3001/v1")
        _default_model = os.environ.get("FREELLMAPI_MODEL", "auto")
        _client = OpenAI(api_key=freellmapi_key, base_url=base_url)
        return _client

    groq_key = os.environ.get("GROQ_API_KEY")
    if not groq_key:
        raise RuntimeError(
            "No LLM backend configured. Set FREELLMAPI_KEY (recommended) "
            "or GROQ_API_KEY before running any script that calls the model."
        )
    _default_model = DEFAULT_MODEL
    _client = OpenAI(
        api_key=groq_key,
        base_url="https://api.groq.com/openai/v1",
    )
    return _client


def call_model(
    system: str,
    user: str,
    model: str = None,
    max_tokens: int = 2000,
    retries: int = 3,
) -> str:
    """
    Single text-in, text-out call. Retries on transient API errors with
    linear backoff. Raises on the final failure rather than swallowing it,
    since a silently-failed fitness evaluation would corrupt benchmark
    results without anyone noticing.
    """
    client = get_client()
    resolved_model = model or _default_model
    last_err = None
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=resolved_model,
                max_completion_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            return response.choices[0].message.content
        except Exception as e:
            last_err = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Model call failed after {retries} attempts: {last_err}")


def call_model_json(
    system: str,
    user: str,
    model: str = None,
    max_tokens: int = 2000,
    retries: int = 3,
) -> dict:
    """
    Same as call_model but parses the response as JSON. The system prompt
    passed in MUST instruct the model to return only JSON, no preamble,
    no markdown fences. This function additionally strips fences if the
    model adds them anyway, since that failure mode is common in practice.
    """
    raw = call_model(system, user, model=model, max_tokens=max_tokens, retries=retries)
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("```")[1]
        if cleaned.startswith("json"):
            cleaned = cleaned[4:]
    cleaned = cleaned.strip().strip("`").strip()
    # Remove control characters (except whitespace) that some models emit
    cleaned = "".join(c for c in cleaned if c >= " " or c in "\n\r\t")
    return json.loads(cleaned)
