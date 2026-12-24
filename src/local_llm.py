"""Structured output from offline models over loopback or private Unix sockets."""

import json
import os
import stat
from pathlib import Path

import httpx

QWEN = "http://127.0.0.1:11471/v1/chat/completions"
GEMMA = "http://127.0.0.1:11472/v1/chat/completions"


def _post(url, request, timeout):
    directory = os.environ.get("MEMDEX_LLM_SOCKET_DIR")
    limits = httpx.Timeout(timeout, connect=1)
    if not directory:
        return httpx.post(url, json=request, timeout=limits, trust_env=False)

    # Stay on private sockets even if a model goes offline on a shared machine.
    path = Path(directory) / ("gemma.sock" if url == GEMMA else "qwen.sock")
    try:
        parent = path.parent.stat()
        if (
            not path.is_absolute()
            or parent.st_uid != os.getuid()
            or stat.S_IMODE(parent.st_mode) != 0o700
            or not stat.S_ISSOCK(path.lstat().st_mode)
        ):
            raise httpx.ConnectError("Invalid local model socket")
    except OSError as exc:
        raise httpx.ConnectError("Local model socket unavailable") from exc
    with httpx.Client(
        transport=httpx.HTTPTransport(uds=str(path), trust_env=False),
        trust_env=False,
        timeout=limits,
    ) as client:
        return client.post("http://localhost/v1/chat/completions", json=request)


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
                response = _post(url, request, timeout)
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
