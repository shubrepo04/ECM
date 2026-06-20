"""
Thin wrapper around the Groq API so every ECM component calls the model
the same way and we can swap models or add retries in one place.

Requires GROQ_API_KEY to be set in the environment.
"""

import os
import json
import time
from groq import Groq

# llama-3.3-70b-versatile is Groq's current general-purpose production
# model, strong enough for the judge/encoder/crossover roles this project
# needs. Override with the `model` argument on any call if you want to
# try a different Groq-hosted model.
DEFAULT_MODEL = "llama-3.3-70b-versatile"

_client = None


def get_client() -> Groq:
    global _client
    if _client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Export it before running "
                "any script that calls the model."
            )
        _client = Groq(api_key=api_key)
    return _client


def call_model(
    system: str,
    user: str,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 2000,
    retries: int = 3,
) -> str:
    """
    Single text-in, text-out call. Retries on transient API errors with
    linear backoff. Raises on the final failure rather than swallowing it,
    since a silently-failed fitness evaluation would corrupt benchmark
    results without anyone noticing.

    Groq's API follows the OpenAI message format: system and user content
    are both entries in the same `messages` list, unlike Anthropic's
    separate `system` parameter.
    """
    client = get_client()
    last_err = None
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=model,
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
    model: str = DEFAULT_MODEL,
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
    return json.loads(cleaned)
