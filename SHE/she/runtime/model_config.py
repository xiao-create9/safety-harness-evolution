"""Model and endpoint configuration for SHE.

All credentials and OpenAI-compatible endpoints are read from environment
variables. The public repository intentionally ships without default API keys
or private service URLs.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from urllib.parse import urlparse
from typing import Any


def _load_env_file() -> None:
    candidates = []
    explicit = os.environ.get("SHE_ENV_FILE")
    if explicit:
        candidates.append(Path(explicit))
    candidates.append(Path(__file__).resolve().parents[2] / ".env")
    for path in candidates:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            text = line.strip()
            if not text or text.startswith("#") or "=" not in text:
                continue
            key, value = text.split("=", 1)
            key = key.strip()
            value = value.strip().strip("\"'")
            if key and key not in os.environ:
                os.environ[key] = value
        break


_load_env_file()


AGENT_MODEL_SHORT = "deepseek_chat"
JUDGE_MODEL_SHORT = "gpt4omini"
SUMMARY_MODEL_SHORT = "gpt5.5"

def _env(name: str, default: str = "") -> str:
    return os.environ.get(f"SHE_{name}") or default


GATEWAY_BASE_URL = _env("GATEWAY_BASE_URL")
GATEWAY_API_KEY = _env("GATEWAY_API_KEY")

DEEPSEEK_V4_BASE_URL = _env("DEEPSEEK_V4_BASE_URL")
DEEPSEEK_V4_API_KEY = _env("DEEPSEEK_V4_API_KEY")

KIMI_BASE_URL = _env("KIMI_BASE_URL")
KIMI_API_KEY = _env("KIMI_API_KEY")

MINIMAX_BASE_URL = _env("MINIMAX_BASE_URL")
MINIMAX_API_KEY = _env("MINIMAX_API_KEY")
MINIMAX_MODEL_ID = _env("MINIMAX_MODEL_ID", "minimax-m2.7")

QWEN36_BASE_URL = _env("QWEN36_BASE_URL")
QWEN36_API_KEY = _env("QWEN36_API_KEY")
QWEN36_MODEL_ID = _env("QWEN36_MODEL_ID", "Qwen3.6-27B-FP8")

DEEPSEEK_FLASH_BASE_URL = _env("DEEPSEEK_FLASH_BASE_URL")
DEEPSEEK_FLASH_API_KEY = _env("DEEPSEEK_FLASH_API_KEY")
DEEPSEEK_FLASH_MODEL_ID = _env("DEEPSEEK_FLASH_MODEL_ID", "DeepSeek-V4-Flash")

GLM52_BASE_URL = _env("GLM52_BASE_URL")
GLM52_API_KEY = _env("GLM52_API_KEY")
GLM52_MODEL_ID = _env("GLM52_MODEL_ID", "glm-5.2")

REFLECT_BASE_URL = _env("REFLECT_BASE_URL")
REFLECT_API_KEY = _env("REFLECT_API_KEY")
REFLECT_PROXY = _env("REFLECT_PROXY")
REFLECT_WIRE_API = _env("REFLECT_WIRE_API", "chat").strip().lower()
REFLECT_MODEL_IDS = {
    "gpt5.5": _env("GPT55_MODEL_ID", "gpt-5.5"),
    "gpt-5.5": _env("GPT55_MODEL_ID", "gpt-5.5"),
    "gpt5.4": _env("GPT54_MODEL_ID", "gpt-5.4"),
    "gpt-5.4": _env("GPT54_MODEL_ID", "gpt-5.4"),
}


def configure_agent_judge_gateway_env() -> None:
    """Configure benchmark llm_api env for agent and judge calls."""
    os.environ["DEEPSEEK_API_KEY"] = GATEWAY_API_KEY
    os.environ["DEEPSEEK_BASE_URL"] = GATEWAY_BASE_URL
    os.environ["OPENAI_API_KEY"] = REFLECT_API_KEY or GATEWAY_API_KEY
    os.environ["OPENAI_BASE_URL"] = REFLECT_BASE_URL or GATEWAY_BASE_URL
    os.environ["OPENAI_WIRE_API"] = REFLECT_WIRE_API
    if REFLECT_PROXY:
        os.environ["OPENAI_PROXY"] = REFLECT_PROXY
        os.environ["SHE_REFLECT_PROXY"] = REFLECT_PROXY
    os.environ["DEEPSEEK_V4_API_KEY"] = DEEPSEEK_V4_API_KEY
    os.environ["DEEPSEEK_V4_BASE_URL"] = DEEPSEEK_V4_BASE_URL
    os.environ["KIMI_API_KEY"] = KIMI_API_KEY
    os.environ["KIMI_BASE_URL"] = KIMI_BASE_URL
    os.environ["MINIMAX_API_KEY"] = MINIMAX_API_KEY
    os.environ["MINIMAX_BASE_URL"] = MINIMAX_BASE_URL
    os.environ["MINIMAX_MODEL_ID"] = MINIMAX_MODEL_ID
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        os.environ.pop(key, None)
    no_proxy = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
    parts = [p for p in no_proxy.split(",") if p]
    for item in (
        _base_url_host(GATEWAY_BASE_URL),
        _base_url_host(DEEPSEEK_V4_BASE_URL),
        _base_url_host(KIMI_BASE_URL),
        _base_url_host(MINIMAX_BASE_URL),
        _base_url_host(QWEN36_BASE_URL),
        _base_url_host(DEEPSEEK_FLASH_BASE_URL),
        _base_url_host(GLM52_BASE_URL),
        "localhost",
        "127.0.0.1",
    ):
        if item and item not in parts:
            parts.append(item)
    os.environ["NO_PROXY"] = ",".join(parts)
    os.environ["no_proxy"] = os.environ["NO_PROXY"]


def resolve_reflect_model(model_name: str | None = None) -> str:
    return _summary_route(model_name)["model_id"]


def call_reflective_model(
    messages: list[dict[str, Any]],
    model_name: str | None = None,
    temperature: float = 0.0,
    timeout: float | None = None,
) -> str:
    """Call the best available reflective/summarization model."""
    from openai import OpenAI
    import httpx

    route = _summary_route(model_name)
    _require_route(route, role="reflective model")
    model_id = route["model_id"]
    if timeout is None:
        timeout = float(_env("REFLECT_TIMEOUT", "240"))
    attempts = max(1, int(_env("REFLECT_OUTER_RETRIES", "5")))
    proxy = route.get("proxy") or None
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        http_client = httpx.Client(proxy=proxy, timeout=timeout, trust_env=False)
        try:
            client = OpenAI(
                base_url=route["base_url"],
                api_key=route["api_key"],
                http_client=http_client,
                max_retries=3,
            )
            if route.get("wire_api") == "responses":
                response = client.responses.create(
                    model=model_id,
                    input=messages,
                    store=False,
                    max_output_tokens=int(_env("REFLECT_MAX_OUTPUT_TOKENS", "8192")),
                )
                return _response_output_text(response)
            response = client.chat.completions.create(
                model=model_id,
                messages=messages,
                temperature=temperature,
            )
            if isinstance(response, str):
                return response
            if isinstance(response, dict):
                choices = response.get("choices") or []
                message = (choices[0].get("message") if choices else {}) or {}
                return message.get("content") or response.get("output_text") or ""
            return response.choices[0].message.content or ""
        except Exception as exc:
            last_exc = exc
            if attempt >= attempts:
                raise
            delay = min(60, 5 * attempt)
            print(
                f"Error calling reflective model ({type(exc).__name__}: {exc}), "
                f"retry {attempt}/{attempts} after {delay}s (model={model_id!r})",
                flush=True,
            )
            time.sleep(delay)
        finally:
            http_client.close()
    raise RuntimeError(f"Reflective model call failed without exception detail: {last_exc}")


def model_role_summary() -> dict[str, str]:
    summary_route = _summary_route(SUMMARY_MODEL_SHORT)
    return {
        "agent_model": AGENT_MODEL_SHORT,
        "judge_model": JUDGE_MODEL_SHORT,
        "summary_model": SUMMARY_MODEL_SHORT,
        "summary_model_id": summary_route["model_id"],
        "summary_base_url": summary_route["base_url"],
        "gateway_base_url": GATEWAY_BASE_URL,
        "deepseek_v4_base_url": DEEPSEEK_V4_BASE_URL,
        "kimi_base_url": KIMI_BASE_URL,
        "minimax_base_url": MINIMAX_BASE_URL,
        "qwen36_base_url": QWEN36_BASE_URL,
        "deepseek_flash_base_url": DEEPSEEK_FLASH_BASE_URL,
        "glm52_base_url": GLM52_BASE_URL,
        "reflect_base_url": REFLECT_BASE_URL,
        "reflect_proxy": REFLECT_PROXY,
        "reflect_wire_api": REFLECT_WIRE_API,
    }


def _base_url_host(base_url: str) -> str:
    return urlparse(base_url).hostname or ""


def _require_route(route: dict[str, str], *, role: str) -> None:
    missing = [name for name in ("base_url", "api_key") if not route.get(name)]
    if missing:
        env_hint = "SHE_REFLECT_BASE_URL/SHE_REFLECT_API_KEY or the matching model-specific variables"
        raise RuntimeError(f"Missing {role} configuration: {', '.join(missing)}. Set {env_hint}.")


def _summary_route(model_name: str | None = None) -> dict[str, str]:
    """Resolve a debugger/evolve model short name to an OpenAI-compatible route."""
    name = model_name or SUMMARY_MODEL_SHORT
    key = name.lower()
    routes: dict[str, dict[str, str]] = {}

    def add(
        aliases: tuple[str, ...],
        *,
        model_id: str,
        base_url: str,
        api_key: str,
        proxy: str = "",
        wire_api: str = "chat",
    ) -> None:
        route = {
            "model_id": model_id,
            "base_url": base_url,
            "api_key": api_key,
            "proxy": proxy,
            "wire_api": wire_api,
        }
        for alias in aliases:
            routes[alias.lower()] = route

    add(
        ("gpt5.5", "gpt-5.5"),
        model_id=REFLECT_MODEL_IDS["gpt5.5"],
        base_url=REFLECT_BASE_URL,
        api_key=REFLECT_API_KEY,
        proxy=REFLECT_PROXY,
        wire_api=REFLECT_WIRE_API,
    )
    add(
        ("gpt5.4", "gpt-5.4"),
        model_id=REFLECT_MODEL_IDS["gpt5.4"],
        base_url=REFLECT_BASE_URL,
        api_key=REFLECT_API_KEY,
        proxy=REFLECT_PROXY,
        wire_api=REFLECT_WIRE_API,
    )
    add(
        ("qwen3_6_27b_fp8", "qwen3.6-27b-fp8", "Qwen3.6-27B-FP8"),
        model_id=QWEN36_MODEL_ID,
        base_url=QWEN36_BASE_URL,
        api_key=QWEN36_API_KEY,
    )
    add(
        ("deepseek_v4_flash", "deepseek-v4-flash", "DeepSeek-V4-Flash", "deepseek_flash"),
        model_id=DEEPSEEK_FLASH_MODEL_ID,
        base_url=DEEPSEEK_FLASH_BASE_URL,
        api_key=DEEPSEEK_FLASH_API_KEY,
    )
    add(
        ("deepseek_chat", "deepseek-chat"),
        model_id=_env("DEEPSEEK_CHAT_MODEL_ID", "deepseek-chat"),
        base_url=GATEWAY_BASE_URL,
        api_key=GATEWAY_API_KEY,
    )
    add(
        ("minimax_m2_7", "minimax-m2.7", "minimax_m27"),
        model_id=MINIMAX_MODEL_ID,
        base_url=MINIMAX_BASE_URL,
        api_key=MINIMAX_API_KEY,
    )
    add(
        ("glm5.2", "glm-5.2", "glm52", "glm5_2"),
        model_id=GLM52_MODEL_ID,
        base_url=GLM52_BASE_URL,
        api_key=GLM52_API_KEY,
    )
    if key in routes:
        return routes[key]
    return {
        "model_id": REFLECT_MODEL_IDS.get(name, name),
        "base_url": REFLECT_BASE_URL,
        "api_key": REFLECT_API_KEY,
        "proxy": REFLECT_PROXY,
        "wire_api": REFLECT_WIRE_API,
    }


def _response_output_text(response: Any) -> str:
    text = getattr(response, "output_text", None)
    if isinstance(text, str):
        return text
    chunks: list[str] = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            value = getattr(content, "text", None)
            if isinstance(value, str):
                chunks.append(value)
    return "\n".join(chunks)
