"""OpenRouter client over plain httpx: retries, JSON validation, token accounting, call budget."""

import logging
import os
import re
import time

import httpx
from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger("resume.llm")
URL = "https://openrouter.ai/api/v1/chat/completions"
_client = httpx.Client(timeout=120)
usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}


def model() -> str:
    return os.getenv("MODEL", "nvidia/nemotron-3-super-120b-a12b")


def reset_usage() -> None:
    usage.update(calls=0, prompt_tokens=0, completion_tokens=0)


def _post(payload: dict) -> dict:
    if usage["calls"] >= int(os.getenv("MAX_LLM_CALLS", "40")):
        raise RuntimeError("LLM call budget exceeded (MAX_LLM_CALLS)")
    key = os.getenv("OPENROUTER_API_KEY", "")
    if not key or "REPLACE_ME" in key:
        raise RuntimeError("Set OPENROUTER_API_KEY in .env")
    headers = {"Authorization": f"Bearer {key}"}
    t0 = time.perf_counter()
    r = None
    for attempt in range(4):
        r = _client.post(URL, json=payload, headers=headers)
        if r.status_code in (429, 500, 502, 503, 504):
            log.warning(
                "OpenRouter returned HTTP %s, retrying in %ss (attempt %d/4)", r.status_code, 2**attempt, attempt + 1
            )
            time.sleep(2**attempt)
            continue
        break
    if r.status_code == 400 and "response_format" in payload:  # provider lacks JSON mode
        log.warning("provider rejected JSON mode (HTTP 400); retrying without response_format")
        payload = {k: v for k, v in payload.items() if k != "response_format"}
        r = _client.post(URL, json=payload, headers=headers)
    r.raise_for_status()
    data = r.json()
    u = data.get("usage") or {}
    usage["calls"] += 1
    usage["prompt_tokens"] += u.get("prompt_tokens", 0)
    usage["completion_tokens"] += u.get("completion_tokens", 0)
    log.debug(
        "LLM call #%d model=%s tokens=%s in / %s out, %.1fs",
        usage["calls"],
        payload.get("model"),
        u.get("prompt_tokens", "?"),
        u.get("completion_tokens", "?"),
        time.perf_counter() - t0,
    )
    return data


def _content(data: dict) -> str:
    return data["choices"][0]["message"].get("content") or ""


def extract_json(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"```(?:json)?", "", text)
    s, e = text.find("{"), text.rfind("}")
    return text[s : e + 1] if s != -1 and e > s else text.strip()


def chat(system: str, user: str, temperature: float = 0.2) -> str:
    data = _post(
        {
            "model": model(),
            "temperature": temperature,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
    )
    return re.sub(r"<think>.*?</think>", "", _content(data), flags=re.S).strip()


def chat_json(system: str, user: str, schema, retries: int = 2):
    """Call the model, validate against a Pydantic schema, feed errors back and retry."""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    last_err = None
    for n in range(retries + 1):
        data = _post(
            {"model": model(), "messages": msgs, "temperature": 0.2, "response_format": {"type": "json_object"}}
        )
        text = _content(data)
        try:
            return schema.model_validate_json(extract_json(text))
        except Exception as e:
            last_err = e
            log.warning(
                "model returned invalid %s JSON (try %d/%d): %s",
                schema.__name__,
                n + 1,
                retries + 1,
                " ".join(str(e).split())[:200],
            )
            log.debug("raw model output: %s", text[:1500])
            msgs += [
                {"role": "assistant", "content": text},
                {"role": "user", "content": f"Invalid JSON: {e}. Return ONLY valid JSON matching the schema."},
            ]
    raise ValueError(f"Model failed to return valid JSON: {last_err}")
