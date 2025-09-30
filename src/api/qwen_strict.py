# src/api/qwen_strict.py
from __future__ import annotations

import os
import json
import logging
import re
import time
from typing import Any, Dict, List, Tuple, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ===================== ENV CONFIG =====================
ENDPOINT = (os.getenv("QWEN_ENDPOINT") or "http://127.0.0.1:11434/v1").rstrip("/")
MODEL = os.getenv("QWEN_MODEL") or "qwen2.5:7b-instruct"
API_KEY = os.getenv("QWEN_API_KEY")  # Ollama ปกติไม่ต้องใช้

# แยก timeout เป็น connect/read ได้ (กำหนดรวมก็ได้)
CONNECT_TIMEOUT = float(
    os.getenv("QWEN_CONNECT_TIMEOUT") or os.getenv("QWEN_TIMEOUT_SEC") or 10
)
READ_TIMEOUT = float(
    os.getenv("QWEN_READ_TIMEOUT") or os.getenv("QWEN_TIMEOUT_SEC") or 90
)
TIMEOUT_TUPLE: Tuple[float, float] = (CONNECT_TIMEOUT, READ_TIMEOUT)

MAX_TOKENS = int(os.getenv("QWEN_MAX_TOKENS") or "256")
MAX_CHARS = int(os.getenv("QWEN_MAX_CHARS") or "3800")
TEMPERATURE = float(os.getenv("QWEN_TEMP") or "0.0")  # เข้มสุดเพื่อลดเพี้ยน
MAX_REASON_CH = int(os.getenv("QWEN_REASON_MAX") or "220")
SEED = os.getenv("QWEN_SEED")  # บาง backend รองรับ seed

# Retry/Backoff (กันหลุดชั่วคราว, 5xx, timeout)
RETRY_TOTAL = int(os.getenv("QWEN_RETRY_TOTAL") or "2")
RETRY_BACKOFF = float(os.getenv("QWEN_RETRY_BACKOFF") or "0.6")

# =============== PROMPTS (ไทย, บังคับ JSON เท่านั้น) ===============
SYS_PROMPT = (
    "คุณเป็นตัวตรวจเทียบข่าว/ข้อความแบบ NLI ภาษาไทย\n"
    "งานของคุณคือสรุปความสัมพันธ์ระหว่าง 'claim' (ข้อความอ้าง) กับ 'news' (บทความข่าว)\n"
    "ให้ตอบเป็น JSON ภาษาไทย 'เพียงอ็อบเจ็กต์เดียว' เท่านั้น โดยมีคีย์:\n"
    "  - relation: หนึ่งใน {'same','unrelated','contradiction','uncertain'}\n"
    "  - reasons: list[str] ให้เหตุผลสั้น ชัด กระชับ (ภาษาไทย)\n"
    "  - conflicts: list[{'q': str, 'a': str}] จุดที่ขัดกัน (อ้างส่วน claim เทียบกับส่วน news)\n"
    "เกณฑ์ตัดสิน (สำคัญ):\n"
    "  • same: เนื้อหาสอดคล้องกัน อ้าง/ยืนยันประเด็นเดียวกัน\n"
    '  • contradiction: เนื้อหาขัดแย้งกันอย่างมีนัย เช่น claim บอก "จะทำ X" แต่ news บอก "จะไม่ทำ/งด X"\n'
    "  • unrelated: คน/เหตุการณ์/ประเด็นคนละเรื่องอย่างชัดเจน\n"
    "  • uncertain: หลักฐานไม่พอ หรือคลุมเครือจริง ๆ เท่านั้น (หลีกเลี่ยงถ้าเห็นสัญญาณตรงข้ามชัด)\n"
    "ตัวอย่างย่อ (เพื่อไกด์):\n"
    '  claim: "จะเร่งเจรจาแบ่งปันผลประโยชน์พลังงานทันทีไม่ต้องรอแก้เขตแดน";\n'
    '  news: "ยืนยันว่าจะไม่เจรจาใด ๆ จนกว่าปมเขตแดนจะยุติ";\n'
    "  ⇒ relation = 'contradiction'.\n"
    "ข้อห้าม: ห้ามพิมพ์คำอธิบายนอก JSON, ห้ามใส่โค้ดบล็อก ``` หรือข้อความอื่นใดนอกอ็อบเจ็กต์ JSON"
)

# โหมดเคร่งครัดย้ำเรื่องรูปแบบ (ใช้ตอน retry)
STRICT_PROMPT_APPEND = (
    "ย้ำอีกครั้ง: ส่งเฉพาะอ็อบเจ็กต์ JSON เดียวตามสเปคเท่านั้น "
    "ห้ามพิมพ์อักษรนอก JSON แม้แต่ตัวเดียว ถ้ายังไม่แน่ใจให้เลือกค่าสถานะที่เหมาะสมที่สุด "
    "และให้เหตุผลสั้น ๆ (ภาษาไทย)."
)


# ===================== SESSION (keep-alive + retry) =====================
def _build_session() -> requests.Session:
    sess = requests.Session()
    retry = Retry(
        total=RETRY_TOTAL,
        read=RETRY_TOTAL,
        connect=RETRY_TOTAL,
        backoff_factor=RETRY_BACKOFF,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET", "POST", "HEAD"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=20)
    sess.mount("http://", adapter)
    sess.mount("https://", adapter)
    return sess


_SESSION = _build_session()

# ===================== HELPERS =====================
_CJK_RE = re.compile(
    r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF"  # Chinese/Japanese Kanji
    r"\u3040-\u309F\u30A0-\u30FF"  # Hiragana/Katakana
    r"\uAC00-\uD7AF]"  # Hangul
)


def _headers() -> dict:
    h = {"Content-Type": "application/json"}
    if API_KEY:
        h["Authorization"] = f"Bearer {API_KEY}"
    return h


def _to_str(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (list, tuple, set)):
        parts = [s for s in (_to_str(x) for x in v) if s]
        return " / ".join(parts)
    if isinstance(v, dict):
        try:
            return json.dumps(v, ensure_ascii=False)
        except Exception:
            return str(v)
    return str(v)


def _is_mostly_cjk(s: str, ratio: float = 0.25) -> bool:
    if not s:
        return False
    cjk = len(_CJK_RE.findall(s))
    return (cjk / max(1, len(s))) >= ratio


def _tidy_thai(s: str) -> str:
    """ทำความสะอาดข้อความและบังคับไทย"""
    s = (s or "").strip()
    if not s:
        return ""
    if _is_mostly_cjk(s):
        return ""
    s = s.replace("นิตยสาร", "บทความข่าว")
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > MAX_REASON_CH:
        s = s[: MAX_REASON_CH - 1].rstrip() + "…"
    return s


def _normalize_reasons(r) -> list[str]:
    if isinstance(r, str):
        r = [r]
    if not isinstance(r, (list, tuple)):
        return []
    out = []
    for x in r:
        s = _tidy_thai(_to_str(x))
        if s:
            out.append(s)
    return out


def _normalize_conflicts(c) -> list[dict]:
    out: list[dict] = []
    if not isinstance(c, (list, tuple)):
        return out
    for item in c:
        if isinstance(item, dict):
            q = _tidy_thai(
                _to_str(
                    item.get("q") or item.get("claim") or item.get("question") or ""
                )
            )
            a = _tidy_thai(
                _to_str(
                    item.get("a")
                    or item.get("answer")
                    or item.get("span")
                    or item.get("evidence")
                    or ""
                )
            )
        else:
            q, a = "", _tidy_thai(_to_str(item))
        if q or a:
            out.append({"q": q, "a": a})
    return out


def _safe_json_extract(txt: str) -> dict:
    txt = (txt or "").strip()
    if not txt:
        return {}
    # มาตรฐาน
    try:
        return json.loads(txt)
    except Exception:
        pass
    # หาโค้ดบล็อก
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", txt, re.S | re.I)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    # จับ JSON ก้อนแรก
    m = re.search(r"\{.*\}", txt, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return {}


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def _trim_for_model(text: str, max_chars: int) -> str:
    t = _squash(text)
    if len(t) <= max_chars:
        return t
    # ตัดกลางเพื่อให้ได้ต้น/ท้าย
    half = max(1, max_chars // 2)
    return f"{t[:half]} … {t[-half:]}"


def _extract_content(data: dict) -> str:
    """
    ดึงข้อความผลลัพธ์แบบ OpenAI-compatible
    รองรับกรณีบางแบ็กเอนด์ใช้ fields แตกต่างเล็กน้อย
    """
    try:
        choices = data.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        content = (msg.get("content") or "").strip()
        if content:
            return content
        # เผื่อมีกรณี text แทน
        return (choices[0].get("text") or "").strip()
    except Exception:
        return ""


def _post_openai_chat(messages: List[Dict[str, Any]], temperature: float) -> dict:
    """
    ยิง /chat/completions แบบ OpenAI-compatible
    1) ลองใส่ response_format ให้ส่ง JSON
    2) ถ้า endpoint ไม่รองรับ → ลองซ้ำแบบถอด response_format ออก
    """
    url = f"{ENDPOINT}/chat/completions"
    payload: Dict[str, Any] = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
        "max_tokens": MAX_TOKENS,
    }
    if SEED:
        # บางแบ็กเอนด์ (เช่น OpenAI-compatible บางตัว) รองรับ seed
        payload["seed"] = int(SEED) if str(SEED).isdigit() else SEED

    # รอบแรก: ขอ JSON ตรง ๆ
    payload_with_format = dict(payload)
    payload_with_format["response_format"] = {"type": "json_object"}

    for attempt, body in enumerate((payload_with_format, payload), start=1):
        try:
            resp = _SESSION.post(
                url, headers=_headers(), json=body, timeout=TIMEOUT_TUPLE
            )
        except requests.exceptions.ReadTimeout as e:
            # ให้ raise ออกไปเพื่อให้ชั้นบนจับแล้วตอบ reason ที่ชัดเจน
            raise
        except requests.RequestException as e:
            # อื่น ๆ ให้ลองรอบถัดไปถ้ามี
            if attempt == 2:
                raise
            continue

        if not resp.ok:
            # 400/404 เพราะ response_format → จะลองรอบถัดไป (body = payload)
            if (
                attempt == 1
                and resp.status_code in (400, 404)
                and "response_format" in (resp.text or "").lower()
            ):
                continue
            # ถ้า 5xx เดี๋ยวให้ Retry ของ Session จัดการมาแล้ว ถ้ายังไม่ ok ก็ raise
            raise RuntimeError(f"http {resp.status_code}: {resp.text[:500]}")

        # พยายาม parse JSON ตามมาตรฐาน
        try:
            return resp.json()
        except ValueError:
            # ถ้าแบ็กเอนด์ส่ง text/plain มา ให้ยัดใส่รูปแบบ choices แบบง่าย ๆ
            txt = (resp.text or "").strip()
            return {"choices": [{"message": {"content": txt}}]}

    # ทฤษฎีไม่ถึงจุดนี้
    raise RuntimeError("unreachable")


def _ask_once(claim: str, news: str, extra_system: str = "") -> dict:
    sys = SYS_PROMPT if not extra_system else f"{SYS_PROMPT}\n\n{extra_system}"
    messages = [
        {"role": "system", "content": sys},
        {
            "role": "user",
            "content": json.dumps({"claim": claim, "news": news}, ensure_ascii=False),
        },
    ]
    data = _post_openai_chat(messages, temperature=TEMPERATURE)
    content = _extract_content(data)
    obj = _safe_json_extract(content)
    return obj


def _finalize(obj: dict) -> dict:
    rel = obj.get("relation", "uncertain")
    if rel not in ("same", "unrelated", "contradiction", "uncertain"):
        rel = "uncertain"

    reasons = _normalize_reasons(obj.get("reasons"))
    conflicts = _normalize_conflicts(
        obj.get("conflicts") or obj.get("conflicting_spans") or []
    )

    # เติมเหตุผลสั้น ๆ ให้เสมอ
    if not reasons:
        if rel == "same":
            reasons = ["ใจความสอดคล้องและกล่าวถึงประเด็นเดียวกัน"]
        elif rel == "contradiction":
            reasons = ["ถ้อยคำ/จุดยืนในข่าวขัดกับข้อความอ้างอย่างชัดเจน"]
        elif rel == "unrelated":
            reasons = ["หัวข้อ/บุคคล/เหตุการณ์คนละเรื่องอย่างมีนัยสำคัญ"]
        else:
            reasons = ["โมเดลยังไม่มั่นใจ ต้องดูบริบทเพิ่ม"]

    return {"relation": rel, "reasons": reasons, "conflicts": conflicts}


# ===================== CORE =====================
def _post_chat(claim: str, news: str) -> dict:
    # รอบแรก
    obj = _ask_once(claim, news, extra_system="")
    if not obj or not isinstance(obj, dict) or "relation" not in obj:
        # รอบสอง (strict สุด ๆ )
        obj = _ask_once(claim, news, extra_system=STRICT_PROMPT_APPEND)

    if not obj or not isinstance(obj, dict):
        return {
            "relation": "uncertain",
            "reasons": ["ผลลัพธ์ไม่เป็น JSON"],
            "conflicts": [],
        }

    return _finalize(obj)


def compare_texts(query: str, article: str) -> dict:
    """
    ฟังก์ชันหลักสำหรับภายนอก:
    - ตัด/บีบข้อความก่อนส่ง
    - กัน error ทุกรูปแบบด้วยข้อความ reason ที่อ่านรู้เรื่อง
    """
    claim = _trim_for_model(query or "", max(600, MAX_CHARS // 4))
    news = _trim_for_model(article or "", MAX_CHARS)
    try:
        return _post_chat(claim, news)
    except requests.exceptions.ReadTimeout as e:
        logging.exception("qwen compare failed (read timeout): %s", e)
        return {
            "relation": "uncertain",
            "reasons": [f"engine error: ReadTimeout (อ่านผลลัพธ์เกิน {READ_TIMEOUT:.0f}s)"],
            "conflicts": [],
        }
    except requests.exceptions.ConnectTimeout as e:
        logging.exception("qwen compare failed (connect timeout): %s", e)
        return {
            "relation": "uncertain",
            "reasons": [
                f"engine error: ConnectTimeout (เชื่อมต่อเกิน {CONNECT_TIMEOUT:.0f}s)"
            ],
            "conflicts": [],
        }
    except requests.exceptions.ConnectionError as e:
        logging.exception("qwen compare failed (connection): %s", e)
        return {
            "relation": "uncertain",
            "reasons": ["engine error: ConnectionError (ต่อไม่ติด/ปลายทางล่ม)"],
            "conflicts": [],
        }
    except RuntimeError as e:
        logging.exception("qwen compare failed (runtime): %s", e)
        return {
            "relation": "uncertain",
            "reasons": [f"engine error: {str(e)[:180]}"],
            "conflicts": [],
        }
    except Exception as e:
        logging.exception("qwen compare failed: %s", e)
        return {
            "relation": "uncertain",
            "reasons": [f"engine error: {type(e).__name__}: {str(e)}"],
            "conflicts": [],
        }


# ===================== HEALTH CHECK =====================
def _try_get_json(url: str) -> Tuple[bool, Any, str]:
    try:
        r = _SESSION.get(
            url, headers=_headers(), timeout=(CONNECT_TIMEOUT, min(10.0, READ_TIMEOUT))
        )
        if not r.ok:
            return False, None, f"http {r.status_code}"
        try:
            return True, r.json(), ""
        except ValueError:
            return False, None, "invalid json"
    except requests.exceptions.Timeout:
        return False, None, "timeout"
    except requests.RequestException as e:
        return False, None, f"{type(e).__name__}: {str(e)}"


def qwen_health() -> dict:
    """
    ตรวจสภาพปลายทางแบบละเอียดขึ้น:
    - ลอง /v1/models (OpenAI-compatible)
    - ถ้าไม่เวิร์ก ลอง /api/tags (สไตล์ Ollama)
    - คืนเหตุผลชัดเจน พร้อม list รุ่นถ้าดึงได้
    """
    info = {
        "ready": False,
        "engine": "openai-compatible",
        "endpoint": ENDPOINT,
        "model": MODEL,
        "reason": "",
        "models": [],
    }

    if "<" in ENDPOINT or ">" in ENDPOINT:
        info["reason"] = "ENDPOINT เป็น placeholder"
        return info

    ok, data, why = _try_get_json(f"{ENDPOINT}/models")
    if not ok:
        # ลอง Ollama style
        ok2, data2, why2 = _try_get_json(f"{ENDPOINT.rsplit('/v1', 1)[0]}/api/tags")
        if not ok2:
            info["reason"] = f"/models {why}; /api/tags {why2}"
            return info
        # Ollama list
        ids = []
        if isinstance(data2, dict) and isinstance(data2.get("models"), list):
            for m in data2["models"]:
                mid = m.get("name") or m.get("model")
                if mid:
                    ids.append(mid)
        info["models"] = ids
        if ids and MODEL not in ids:
            info["reason"] = f"model '{MODEL}' ไม่พบใน /api/tags (จะลองตอนเรียกจริง)"
        info["ready"] = True
        return info

    # OpenAI-compatible list
    ids = [
        x.get("id") or x.get("name")
        for x in (data.get("data") or [])
        if isinstance(x, dict)
    ]
    info["models"] = [i for i in ids if i]
    if ids and MODEL not in ids:
        info["reason"] = f"model '{MODEL}' ไม่พบใน /models (จะลองตอนเรียกจริง)"
    info["ready"] = True
    return info
