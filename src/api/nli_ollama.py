from __future__ import annotations
import os
import json
import requests
from typing import Any, Dict, List

DEFAULT_ENDPOINT = os.environ.get("QWEN_ENDPOINT", "http://127.0.0.1:11434/v1").rstrip(
    "/"
)
DEFAULT_MODEL = os.environ.get("QWEN_MODEL", "qwen2.5:7b-instruct")
DEFAULT_TEMPERATURE = float(os.environ.get("QWEN_TEMPERATURE", "0.2"))
API_KEY = os.environ.get("QWEN_API_KEY", "")  # ไม่จำเป็นสำหรับ Ollama


def _build_headers() -> Dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    return headers


def _openai_v1_chat(
    messages: List[Dict[str, str]], temperature: float
) -> Dict[str, Any]:
    """
    เรียก OpenAI-compatible /v1/chat/completions ของ Ollama
    คืนค่า dict ของ response ทั้งก้อน
    """
    url = f"{DEFAULT_ENDPOINT}/chat/completions"
    payload = {
        "model": DEFAULT_MODEL,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }
    resp = requests.post(url, headers=_build_headers(), json=payload, timeout=120)
    resp.raise_for_status()
    try:
        return resp.json()
    except Exception:
        raise RuntimeError(f"Failed to parse JSON from {url}: {resp.text[:500]}")


def _ensure_messages(obj_messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    norm = []
    for m in obj_messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        norm.append({"role": role, "content": content})
    return norm


def _call_chat(
    messages: List[Dict[str, str]], temperature: float = DEFAULT_TEMPERATURE
) -> Dict[str, Any]:
    return _openai_v1_chat(_ensure_messages(messages), temperature)


def ollama_chat(
    messages: List[Dict[str, str]], temperature: float = DEFAULT_TEMPERATURE
) -> Dict[str, Any]:
    return _call_chat(messages, temperature)


def qwen_llm_fn(
    messages: List[Dict[str, str]], temperature: float = DEFAULT_TEMPERATURE
) -> str:
    data = _call_chat(messages, temperature)
    try:
        return data["choices"][0]["message"]["content"]
    except Exception:
        return json.dumps(data, ensure_ascii=False)
