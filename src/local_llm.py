"""Structured output from the offline, loopback-only language models."""

import json

import httpx

QWEN = "http://127.0.0.1:11471/v1/chat/completions"
GEMMA = "http://127.0.0.1:11472/v1/chat/completions"


def complete(
    system,
    user,
    *,
    name,
    schema,
    temperature,
    max_tokens,
    timeout,
    creative=False,
    allow_fallback=True,
):
    request = {
        "model": "memdex-ideas",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": name, "strict": True, "schema": schema},
        },
        "temperature": temperature,
        "max_tokens": max_tokens,
        "cache_prompt": True,
    }
    try:
        # Older installations have only Qwen. Never replay a slow or
        # partially completed generation against a second model.
        for url in (GEMMA, QWEN) if creative else (QWEN,):
            try:
                response = httpx.post(
                    url,
                    json=request,
                    timeout=httpx.Timeout(timeout, connect=1),
                    trust_env=False,
                )
                break
            except httpx.ConnectError:
                if url == QWEN or not allow_fallback:
                    raise
        response.raise_for_status()
        message = response.json()["choices"][0]["message"]
        return json.loads(message["content"])
    except httpx.HTTPError:
        raise RuntimeError("Idea model unavailable") from None
    except (ValueError, KeyError, TypeError, IndexError):
        return None
