# -*- coding: utf-8 -*-
"""Small provider adapter for evidence-card LLM calls.

Secrets may come from environment variables or from an ignored local JSON
file.  They are never returned to callers or written to experiment outputs.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Tuple

from config import (
    WORKSPACE_ROOT,
    DEEPSEEK_API_URL,
    DEEPSEEK_MODEL,
    PipelineConfig,
    jsonable,
)


DEFAULT_DASHSCOPE_API_URL = (
    "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
)
DEFAULT_LOCAL_SECRETS_PATH = os.path.join(
    WORKSPACE_ROOT,
    ".secrets",
    "llm_api_keys.json",
)


def _load_local_secrets(path: str) -> Dict[str, str]:
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as stream:
        raw = json.load(stream)
    if not isinstance(raw, dict):
        raise ValueError("The local LLM secrets file must contain a JSON object.")
    return {str(key): str(value).strip() for key, value in raw.items()}


def _resolve_api_key(config: PipelineConfig) -> str:
    provider = config.llm_provider
    env_name = config.llm_api_key_env.strip()
    if not env_name:
        env_name = (
            "LLM_DASHSCOPE_API_KEY"
            if provider == "dashscope"
            else "LLM_DEEPSEEK_API_KEY"
        )
    key = os.environ.get(env_name, "").strip()
    if key:
        return key

    secrets_path = config.llm_secrets_path or DEFAULT_LOCAL_SECRETS_PATH
    secrets = _load_local_secrets(secrets_path)
    key = secrets.get(provider, "").strip()
    if key:
        return key

    # Public release: environment or ignored local secret file only.
    if not key:
        raise RuntimeError(
            f"No API key configured for provider={provider!r}. Set {env_name} "
            f"or add a {provider!r} entry to {secrets_path}."
        )
    return key


def _provider_settings(config: PipelineConfig) -> Tuple[str, str]:
    if config.llm_provider == "deepseek":
        return (
            config.llm_api_url.strip() or DEEPSEEK_API_URL,
            config.llm_model.strip() or DEEPSEEK_MODEL,
        )
    if config.llm_provider == "dashscope":
        model = config.llm_model.strip()
        if not model:
            raise ValueError("llm_model is required for provider='dashscope'.")
        return (
            config.llm_api_url.strip() or DEFAULT_DASHSCOPE_API_URL,
            model,
        )
    raise ValueError(f"Unknown llm_provider: {config.llm_provider}")


def call_chat_json(
    prompt: str,
    config: PipelineConfig,
) -> Tuple[str, Dict[str, Any]]:
    """Call one provider and return content plus non-secret audit metadata."""
    key = _resolve_api_key(config)
    api_url, requested_model = _provider_settings(config)
    payload: Dict[str, Any] = {
        "model": requested_model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an expert in hyperspectral remote sensing, spectral "
                    "analysis, latent representation reasoning, and spatial morphology. "
                    "Make comparative, evidence-based decisions and return valid JSON."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": config.llm_temperature,
        "response_format": {"type": "json_object"},
    }
    # Qwen mixed-thinking models must use non-thinking mode for JSON mode.
    # Do not add this field to legacy DeepSeek requests.
    if config.llm_provider == "dashscope":
        payload["enable_thinking"] = bool(config.llm_enable_thinking)

    request = urllib.request.Request(
        api_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=config.llm_timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
            response_headers = dict(response.headers.items())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"{config.llm_provider} HTTP {exc.code}: {body}"
        ) from exc

    elapsed_seconds = time.perf_counter() - started
    metadata = {
        "provider": config.llm_provider,
        "requested_model": requested_model,
        "returned_model": result.get("model"),
        "request_id": result.get("id")
        or response_headers.get("x-request-id")
        or response_headers.get("X-Request-Id"),
        "usage": jsonable(result.get("usage", {})),
        "elapsed_seconds": round(elapsed_seconds, 6),
        "temperature": config.llm_temperature,
        "thinking_enabled": (
            bool(config.llm_enable_thinking)
            if config.llm_provider == "dashscope"
            else None
        ),
    }
    return result["choices"][0]["message"]["content"], metadata
