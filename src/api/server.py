from __future__ import annotations

import os
import re
import json
from urllib.parse import quote_plus
from datetime import datetime, date
from typing import List, Dict, Any, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

from fastapi import FastAPI, Query, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from .schemas import (
    VerifyRequest,
    RetrievalResponse,
    VerifyResponse,
    NLIResult,
    NliScores,
    PerResultAnalysis,
    CompareVerdict,
)
from .retriever import VectorRetriever

# ===================== QWEN ENGINE (OpenAI-compatible) =====================
QWEN_AVAILABLE = False
QWEN_HEALTH = {
    "ready": False,
    "engine": "openai-compatible",
    "endpoint": "",
    "model": "",
    "reason": "",
}
try:
    from .qwen_strict import compare_texts, qwen_health  # type: ignore

    QWEN_HEALTH = qwen_health()
    QWEN_AVAILABLE = bool(QWEN_HEALTH.get("ready"))
except Exception:
    QWEN_AVAILABLE = False

# ซ่อนรายละเอียดเออเรอร์ของ Qwen ได้ด้วย ENV (ค่าเริ่มต้นซ่อน)
QWEN_VERBOSE_ERRORS = os.getenv("QWEN_VERBOSE_ERRORS", "0") == "1"


def _sanitize_compare(res: dict) -> dict:
    """Normalize output from qwen_strict.compare_texts to a unified shape."""
    rel = res.get("relation", "uncertain")
    reasons = res.get("reasons") or []
    if isinstance(reasons, str):
        reasons = [reasons]
    reasons = [str(x) for x in reasons]

    conflicts = []
    raw = res.get("conflicts") or []
    if isinstance(raw, (list, tuple)):
        for c in raw:
            if isinstance(c, dict):
                q = c.get("q", "")
                a = c.get("a", "")
            else:
                q, a = "", c
            if isinstance(q, (list, tuple)):
                q = " / ".join(str(x) for x in q)
            if isinstance(a, (list, tuple)):
                a = " / ".join(str(x) for x in a)
            conflicts.append({"q": str(q), "a": str(a)})

    return {"relation": rel, "reasons": reasons, "conflicts": conflicts}


def _err_text(msg: str) -> str:
    return msg if QWEN_VERBOSE_ERRORS else "NLI engine unavailable — skipped"


def run_qwen_compare(query: str, article: str) -> CompareVerdict:
    """
    พยายามเรียก Qwen เสมอ ไม่ gate ด้วย health.
    ถ้าเอนจินมีปัญหา compare_texts() จะคืน uncertain พร้อมเหตุผล (engine error) อยู่แล้ว
    """
    try:
        res = _sanitize_compare(compare_texts(query, article))
        return CompareVerdict(
            same_topic=(res.get("relation") in ("same", "contradiction")),
            relation=res.get("relation", "uncertain"),
            reasons=res.get("reasons", []),
            conflicting_spans=res.get("conflicts", []),
        )
    except Exception as e:
        # กันไว้รอบสุดท้าย
        return CompareVerdict(
            same_topic=False,
            relation="uncertain",
            reasons=[_err_text(f"engine error: {type(e).__name__}: {str(e)}")],
            conflicting_spans=[],
        )


# ===================== Utils =====================
def _safe_float(x, default=0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


# ===================== Time Guard (Thai dates) =====================
THAI_MONTHS = {
    "ม.ค.": 1,
    "ก.พ.": 2,
    "มี.ค.": 3,
    "เม.ย.": 4,
    "พ.ค.": 5,
    "มิ.ย.": 6,
    "ก.ค.": 7,
    "ส.ค.": 8,
    "ก.ย.": 9,
    "ต.ค.": 10,
    "พ.ย.": 11,
    "ธ.ค.": 12,
    "มกราคม": 1,
    "กุมภาพันธ์": 2,
    "มีนาคม": 3,
    "เมษายน": 4,
    "พฤษภาคม": 5,
    "มิถุนายน": 6,
    "กรกฎาคม": 7,
    "สิงหาคม": 8,
    "กันยายน": 9,
    "ตุลาคม": 10,
    "พฤศจิกายน": 11,
    "ธันวาคม": 12,
}

# ENV tuning
TIME_MISMATCH_DAYS = int(os.getenv("TIME_MISMATCH_DAYS", "2"))
TIME_GUARD_TOPICS = os.getenv(
    "TIME_GUARD_TOPICS",
    "อุตุนิยมวิทยา,พยากรณ์,อากาศ,ฝน,พายุ,คลื่นลม,มรสุม,พยากรณ์อากาศ,กรมอุตุ,กรมอุตุนิยม",
).split(",")


def _is_time_sensitive_query(q: str) -> bool:
    qlow = (q or "").lower()
    for kw in TIME_GUARD_TOPICS:
        kw = kw.strip()
        if not kw:
            continue
        if kw.lower() in qlow:
            return True
    return False


DATE_PAT = re.compile(
    r"(?P<d>\d{1,2})\s*(?:เดือน)?(?P<m>ม\.ค\.|ก\.พ\.|มี\.ค\.|เม\.ย\.|พ\.ค\.|มิ\.ย\.|ก\.ค\.|ส\.ค\.|ก\.ย\.|ต\.ค\.|พ\.ย\.|ธ\.ค\.|มกราคม|กุมภาพันธ์|มีนาคม|เมษายน|พฤษภาคม|มิถุนายน|กรกฎาคม|สิงหาคม|กันยายน|ตุลาคม|พฤศจิกายน|ธันวาคม)"
    r"\s*(?:พ\.ศ\.)?\s*(?P<y>\d{2,4})"
)


def _to_gregorian(year_num: int) -> int:
    # ถ้าเป็นปี พ.ศ. (>=2400) แปลงเป็น ค.ศ.
    if year_num >= 2400:
        return year_num - 543
    # ถ้าเป็นเลขสองหลัก เช่น 68 → สันนิษฐานเป็น 2568 พ.ศ. → 2025 ค.ศ.
    if 0 <= year_num < 100:
        return (year_num + 2500) - 543
    return year_num


def parse_thai_date(text: Optional[str]) -> Optional[date]:
    if not text:
        return None
    m = DATE_PAT.search(text)
    if not m:
        return None
    try:
        d = int(m.group("d"))
        mname = m.group("m")
        y = int(m.group("y"))
        month = THAI_MONTHS.get(mname, None)
        if not month:
            return None
        gy = _to_gregorian(y)
        return date(gy, month, d)
    except Exception:
        return None


def parse_any_date_field(s: Optional[str]) -> Optional[date]:
    """ลอง parse จากฟิลด์ date ของข่าว (รองรับ ISO / ไทย)"""
    if not s:
        return None
    # ISO-like first
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt).date()
        except Exception:
            pass
    # Thai textual date
    return parse_thai_date(s)


def extract_result_date(r: dict) -> Optional[date]:
    """พยายามดึงวันที่ของข่าวจากหลายแหล่งในผลลัพธ์"""
    dt = parse_any_date_field(r.get("date"))
    if dt:
        return dt
    dt = parse_thai_date(r.get("content") or "")
    if dt:
        return dt
    dt = parse_thai_date(r.get("title") or "")
    return dt


def extract_query_date(q: str) -> Optional[date]:
    """ดึงวันที่จาก query (รองรับรูปแบบไทย)"""
    dt = parse_thai_date(q)
    if dt:
        return dt
    m = re.search(
        r"(?P<d>\d{1,2})\s*(?P<m>ม\.ค\.|ก\.พ\.|มี\.ค\.|เม\.ย\.|พ\.ค\.|มิ\.ย\.|ก\.ค\.|ส\.ค\.|ก\.ย\.|ต\.ค\.|พ\.ย\.|ธ\.ค\.|มกราคม|กุมภาพันธ์|มีนาคม|เมษายน|พฤษภาคม|มิถุนายน|กรกฎาคม|สิงหาคม|กันยายน|ตุลาคม|พฤศจิกายน|ธันวาคม)",
        q or "",
    )
    if m:
        try:
            d = int(m.group("d"))
            month = THAI_MONTHS[m.group("m")]
            today = datetime.now().date()
            return date(today.year, month, d)
        except Exception:
            pass
    return None


def days_between(a: date, b: date) -> int:
    return abs((a - b).days)


# --------------------- Unrelated simplifier (no conflict spans) ---------------------
def simplify_unrelated(verdicts: List[CompareVerdict]) -> List[CompareVerdict]:
    """
    สำหรับผลที่เป็น 'unrelated' ให้สรุปเหตุผลแบบสั้น ๆ (1–2 ข้อ) และลบ conflicting_spans
    เพื่อให้เรนเดอร์ไวขึ้นตามที่ต้องการ
    """
    out: List[CompareVerdict] = []
    for v in verdicts:
        if v is None:
            out.append(v)
            continue
        rel = (v.relation or "").lower().strip()
        if rel == "unrelated":
            v.conflicting_spans = []
            rs = [r for r in (v.reasons or []) if isinstance(r, str) and r.strip()]
            compact: List[str] = []
            for r in rs:
                r = r.strip()
                if r not in compact and len(r) <= 140:
                    compact.append(r)
                if len(compact) >= 2:
                    break
            if not compact:
                compact = ["เนื้อหาไม่ใช่เรื่องเดียวกัน"]
            v.reasons = compact
        out.append(v)
    return out


# ===================== Time-aware Guard =====================
def apply_time_guard(
    query: str,
    results: List[dict],
    verdicts: List[CompareVerdict],
) -> Tuple[List[CompareVerdict], Dict[str, Any]]:
    """
    ถ้าเป็นหัวข้ออากาศ/พยากรณ์ และ query_date กับ article_date ต่างกันเกิน TIME_MISMATCH_DAYS:
    - ถ้า verdict เป็น 'contradiction' หรือ 'same' → downgrade เป็น 'unrelated' และเติมเหตุผล
    - นับจำนวนที่โดน time-mismatch เพื่อใช้คุม banner
    """
    time_sensitive = _is_time_sensitive_query(query)
    if not time_sensitive:
        return verdicts, {"time_guard": False}

    qd = extract_query_date(query)
    mismatched = 0
    adj: List[CompareVerdict] = []

    for i, v in enumerate(verdicts):
        r = results[i]
        ad = extract_result_date(r)
        if qd and ad and days_between(qd, ad) > TIME_MISMATCH_DAYS:
            mismatched += 1
            if (v.relation or "").lower() in ("contradiction", "same"):
                new = CompareVerdict(
                    same_topic=False,
                    relation="unrelated",
                    reasons=[
                        f"ข้าม / ปรับเป็น unrelated เพราะวันที่คนละช่วง: claim {qd.isoformat()} vs news {ad.isoformat()} (>{TIME_MISMATCH_DAYS} วัน)"
                    ]
                    + (v.reasons or []),
                    conflicting_spans=[],
                )
                adj.append(new)
                continue
            else:
                v.reasons = [
                    f"หมายเหตุ: วันที่ claim {qd.isoformat()} vs news {ad.isoformat()} (>{TIME_MISMATCH_DAYS} วัน)"
                ] + (v.reasons or [])
        adj.append(v)

    return adj, {
        "time_guard": True,
        "query_date": qd.isoformat() if qd else None,
        "mismatched": mismatched,
        "checked": len(verdicts),
    }


# ===================== NLI SUMMARY (WEIGHTED) =====================
CONTRA_TOP_MIN = _safe_float(
    os.getenv("NLI_CONTRA_TOP_MIN", "0.85"), 0.85
)  # sim ≥ 0.85
CONTRA_SHARE_MIN = _safe_float(os.getenv("NLI_CONTRA_SHARE_MIN", "0.40"), 0.40)  # ≥ 40%


def nli_summary_weighted(
    per_results: List[CompareVerdict],
    results: List[dict],
) -> tuple[NLIResult, dict]:
    """
    สรุปผลแบบถ่วงน้ำหนักตาม similarity (results[i]['score'])
    คืน (NLIResult, meta) โดย meta ใช้ตัดสิน banner
    """
    n = max(1, len(per_results))
    sims: List[float] = []
    for i in range(n):
        s = _safe_float((results[i] or {}).get("score", 0.0), 0.0)
        sims.append(max(0.0, s))

    ssum = sum(sims)
    if ssum <= 0:
        weights = [1.0 / n] * n
    else:
        weights = [s / ssum for s in sims]

    ent_w = neu_w = con_w = 0.0
    max_contra_score = 0.0

    for w, v in zip(weights, per_results):
        rel = (v.relation or "uncertain").strip().lower()
        if rel == "same":
            ent_w += w
        elif rel == "contradiction":
            con_w += w
        else:
            neu_w += w

    for i, v in enumerate(per_results):
        if (v.relation or "").lower() == "contradiction":
            max_contra_score = max(max_contra_score, sims[i])

    total_w = max(1e-9, ent_w + neu_w + con_w)
    scores = NliScores(
        entailment=round(ent_w / total_w * 100, 2),
        neutral=round(neu_w / total_w * 100, 2),
        contradiction=round(con_w / total_w * 100, 2),
    )

    # label แบบ argmax
    label = "neutral"
    if ent_w > con_w and ent_w > neu_w:
        label = "entailment"
    elif con_w > ent_w and con_w > neu_w:
        label = "contradiction"

    meta = {
        "contra_share": con_w / total_w,
        "max_contra_score": max_contra_score,
        "any_contra_high": max_contra_score >= CONTRA_TOP_MIN,
        # เก็บน้ำหนักดิบไว้ใช้คำนวณ credibility/evidence
        "weights": {"ent": ent_w, "neu": neu_w, "con": con_w, "sum": total_w},
        "item_weights": weights,  # สำหรับ evidence adjust
    }
    return NLIResult(label=label, scores=scores), meta


# ========== ความน่าเชื่อถือ (Credibility) ==========
def _cred_label(score: float) -> str:
    if score >= 70.0:
        return "น่าเชื่อถือสูง"
    elif score >= 40.0:
        return "พอใช้ ต้องติดตาม"
    return "น่าเชื่อถือต่ำ"


def credibility_from_scores(scores: NliScores) -> Dict[str, Any]:
    """
    คำนวณคะแนน 'ความน่าเชื่อถือ' ของ claim จากผลทั้งหมด (0–100)
    สูตรตั้งต้น: score = entailment + 0.5 × neutral
    """
    ent = _safe_float(scores.entailment, 0.0)
    neu = _safe_float(scores.neutral, 0.0)
    con = _safe_float(scores.contradiction, 0.0)
    raw = ent + 0.5 * neu
    score = max(0.0, min(100.0, round(raw, 2)))
    return {
        "score": score,
        "label": _cred_label(score),
        "formula": "score = entailment + 0.5×neutral",
        "components": {"entailment": ent, "neutral": neu, "contradiction": con},
    }


# ===== Evidence adjustment: บูสต์เมื่อ same+real / ลดเมื่อ contradiction (ชัดเจน) =====
# ปรับแรงบูสต์/โทษได้ด้วย ENV
BOOST_SAME_REAL_MAX = _safe_float(os.getenv("BOOST_SAME_REAL_MAX", "12"), 12.0)
BOOST_SAME_REAL_SCALE = _safe_float(
    os.getenv("BOOST_SAME_REAL_SCALE", "18"), 18.0
)  # per 100 weight → *0.18

PENALTY_CONTRA_MAX = _safe_float(os.getenv("PENALTY_CONTRA_MAX", "18"), 18.0)
PENALTY_CONTRA_SCALE = _safe_float(
    os.getenv("PENALTY_CONTRA_SCALE", "26"), 26.0
)  # per 100 weight → *0.26
EXTRA_PENALTY_CONTRA_TOP = _safe_float(
    os.getenv("EXTRA_PENALTY_CONTRA_TOP", "4"), 4.0
)  # ถ้าพบ contra ที่ similarity สูงมาก


def evidence_adjustment(
    per_results: List[CompareVerdict], results: List[dict], nli_meta: dict
) -> tuple[float, Dict[str, Any]]:
    """
    ใช้ item_weights จาก nli_meta เพื่อวัด ‘น้ำหนัก’ ของแต่ละหลักฐาน
    + บวกคะแนนถ้ามี same และ label ข่าวเป็น real (ถือเป็นหลักฐานเชิงบวก)
    - หักคะแนนตามสัดส่วนของ contradiction (ถือเป็นหลักฐานเชิงลบ)
    * ทั้งหมดจำกัดเพดาน ไม่ทำให้ “การันตี 100%” จากหลักฐานตัวเดียว
    """
    ws: List[float] = list(nli_meta.get("item_weights") or [])
    if not ws:
        # เผื่อกรณีที่ไม่มี meta ก็เฉลี่ยเท่ากัน
        n = max(1, len(per_results))
        ws = [1.0 / n] * n

    same_real_w = 0.0
    contra_w = 0.0
    for i, v in enumerate(per_results):
        rel = (v.relation or "").lower().strip()
        w = ws[i] if i < len(ws) else 0.0
        lab = str((results[i] or {}).get("label", "")).lower()

        if rel == "same" and lab == "real":
            same_real_w += w
        if rel == "contradiction":
            contra_w += w

    # แปลง weight (0..1) → จุดเพิ่ม/ลดคะแนน
    pos = min(
        BOOST_SAME_REAL_MAX,
        round(same_real_w * 100 * (BOOST_SAME_REAL_SCALE / 100.0), 2),
    )
    neg = min(
        PENALTY_CONTRA_MAX, round(contra_w * 100 * (PENALTY_CONTRA_SCALE / 100.0), 2)
    )
    if nli_meta.get("any_contra_high"):
        neg = min(PENALTY_CONTRA_MAX, round(neg + EXTRA_PENALTY_CONTRA_TOP, 2))

    adj = round(pos - neg, 2)
    return adj, {
        "same_real_weight": round(same_real_w, 4),
        "contra_weight": round(contra_w, 4),
        "pos": pos,
        "neg": neg,
        "extra_neg_top": bool(nli_meta.get("any_contra_high")),
        "adj": adj,
    }


def apply_cred_adjust(base: Dict[str, Any], delta: float) -> Dict[str, Any]:
    """ปรับคะแนนความน่าเชื่อถือด้วย delta และคืนโครงสร้างเดิม (อัปเดต label ให้ตรง)"""
    new_score = max(
        0.0, min(100.0, round(_safe_float(base.get("score"), 0.0) + delta, 2))
    )
    out = dict(base)
    out["score"] = new_score
    out["label"] = _cred_label(new_score)
    out["adjustment"] = delta
    return out


# ===================== FastAPI APP =====================
app = FastAPI(
    title="Thai Fake News Checker",
    version="3.3 (Vector-first + Qwen + TimeGuard + Credibility + EvidenceAdjust)",
)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

WEB_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "web")
app.mount("/app", StaticFiles(directory=WEB_DIR, html=True), name="app")


@app.get("/")
def root_redirect():
    return RedirectResponse(url="/app/")


# ===================== Retriever =====================
retriever = VectorRetriever(
    meta_path=os.environ.get("NEWS_META", "data/embeddings/news_meta.parquet"),
    emb_path=os.environ.get("NEWS_EMB", "data/embeddings/news_embeddings.npy"),
    index_path=os.environ.get("NEWS_INDEX", "data/embeddings/news_index.faiss"),
)

# ===== URL helpers (เติมลิงก์ตรงจาก meta และ fallback เป็น Google) =====
ALT_URL_KEYS = ("url", "link", "display_url", "source_url", "href")

SOURCE_DOMAIN_MAP: Dict[str, str] = {
    "ไทยรัฐออนไลน์": "thairath.co.th",
    "ประชาชาติธุรกิจ": "prachachat.net",
    "สนุกดอทคอม": "sanook.com",
    "มติชนออนไลน์": "matichon.co.th",
    "กรุงเทพธุรกิจ": "bangkokbiznews.com",
    "เดลินิวส์": "dailynews.co.th",
    "ไทยพีบีเอส": "thaipbs.or.th",
    "พีพีทีวี": "pptvhd36.com",
    "คมชัดลึก": "komchadluek.net",
    "THE STANDARD": "thestandard.co",
    "ข่าวสด": "khaosod.co.th",
    "ผู้จัดการออนไลน์": "mgronline.com",
}


def _coalesce_url_from_alt_keys(r: Dict[str, Any]) -> str:
    for k in ALT_URL_KEYS:
        v = (r.get(k) or "").strip()
        if v:
            return v
    return ""


def _url_from_meta_by_row_id(row_id: Any) -> str:
    meta = getattr(retriever, "meta", None)
    if meta is None:
        return ""

    def _row_get(row, key):
        try:
            if isinstance(row, dict):
                return row.get(key, "")
            if hasattr(row, "get"):
                return row.get(key, "")
            if hasattr(row, "__getitem__"):
                return row[key]
        except Exception:
            return ""
        return ""

    def _row_to_url(row) -> str:
        for k in ALT_URL_KEYS:
            v = str(_row_get(row, k) or "").strip()
            if v:
                return v
        return ""

    try:
        if hasattr(meta, "iloc"):  # pandas DataFrame
            if isinstance(row_id, int) and 0 <= row_id < len(meta):
                u = _row_to_url(meta.iloc[row_id])
                if u:
                    return u
            cols = set(getattr(meta, "columns", []))
            for key in ("row_id", "id"):
                if key in cols:
                    sel = meta[meta[key] == row_id]
                    if getattr(sel, "empty", True) is False:
                        return _row_to_url(sel.iloc[0])
        elif isinstance(meta, list):  # list of dicts
            if isinstance(row_id, int) and 0 <= row_id < len(meta):
                u = _row_to_url(meta[row_id])
                if u:
                    return u
            for row in meta:
                if isinstance(row, dict) and (
                    row.get("row_id") == row_id or row.get("id") == row_id
                ):
                    u = _row_to_url(row)
                    if u:
                        return u
    except Exception:
        pass
    return ""


def _ensure_url(r: Dict[str, Any]) -> Dict[str, Any]:
    r = dict(r)
    cur = _coalesce_url_from_alt_keys(r)
    if cur:
        r["url"] = cur
        return r

    rid = r.get("row_id") or r.get("id")
    via_meta = _url_from_meta_by_row_id(rid)
    if via_meta:
        r["url"] = via_meta
        return r

    title = (r.get("title") or "").strip()
    source = (r.get("source") or "").strip()
    dom = SOURCE_DOMAIN_MAP.get(source, "").strip()

    if title:
        r["url"] = (
            f"https://www.google.com/search?q=site:{dom}+{quote_plus(title)}"
            if dom
            else f"https://www.google.com/search?q={quote_plus(title)}"
        )
    else:
        preview = (r.get("content_preview") or r.get("content") or "").strip()
        r["url"] = (
            f"https://www.google.com/search?q={quote_plus(preview[:80])}"
            if preview
            else None
        )
    return r


# ===================== HEALTH =====================
@app.get("/health")
def health() -> Dict[str, Any]:
    """
    ส่งสถานะระบบให้หน้าเว็บ debug ได้ง่าย
    """
    sim_metric_env = os.getenv("SIM_METRIC", "vec")
    retriever_status = {
        "sim_metric": sim_metric_env,  # retriever นี้ใช้เวกเตอร์เท่านั้น
        "meta_path": getattr(retriever, "meta_path", None),
        "emb_path": getattr(retriever, "emb_path", None),
        "index_path": getattr(retriever, "index_path", None),
        "vec_ready": bool(getattr(retriever, "emb", None) is not None),
        "faiss_ok": bool(getattr(retriever, "faiss_ok", False)),
        "embed_model": getattr(retriever, "model_name", None),
    }

    thresholds = {
        "vec": float(os.getenv("VEC_MIN_SIM", "0.15")),
        "bow": float(os.getenv("BOW_MIN_SIM", "0.15")),
    }
    sim_threshold = thresholds.get(sim_metric_env, thresholds["vec"])

    return {
        "ok": True,
        "mode": "vector-first+qwen (no-gate)",
        "qwen_ready": QWEN_AVAILABLE,
        "engine": QWEN_HEALTH.get("engine"),
        "endpoint": QWEN_HEALTH.get("endpoint"),
        "model": QWEN_HEALTH.get("model"),
        "reason": QWEN_HEALTH.get("reason"),
        "retriever": retriever_status,
        "thresholds": thresholds,
        "sim_threshold": sim_threshold,
        "nli_rules": {
            "contra_top_min": CONTRA_TOP_MIN,
            "contra_share_min": CONTRA_SHARE_MIN,
        },
        "time_guard": {
            "enabled": True,
            "topics": TIME_GUARD_TOPICS,
            "days": TIME_MISMATCH_DAYS,
        },
        "qwen": QWEN_AVAILABLE,
        "qwen_ping": QWEN_AVAILABLE,
    }


# ===================== API =====================
@app.get("/api/search", response_model=RetrievalResponse)
def api_search(q: str = Query(..., description="ข้อความข่าว"), k: int = 5):
    results = retriever.search(q, k=k)
    results = [_ensure_url(r) for r in results]
    return {"query": q, "results": results}


def _compare_worker(
    query: str,
    content: str,
    sim: float,
    metric: str,
    thresholds: dict,
) -> CompareVerdict:
    """
    ถ้า similarity ต่ำกว่า threshold → ข้าม Qwen และปักธง unrelated พร้อมเหตุผล
    มิฉะนั้นเรียก Qwen เพื่อสรุปความสัมพันธ์
    """
    try:
        thr = float(thresholds.get(metric, 0.0))
    except Exception:
        thr = 0.0

    if sim < thr:
        nice_metric = "vector" if metric == "vec" else "bow"
        return CompareVerdict(
            same_topic=False,
            relation="unrelated",
            reasons=[
                f"{nice_metric} similarity {sim:.3f} < threshold {thr:.3f} — skipped Qwen",
                "เนื้อหาไม่ใช่เรื่องเดียวกัน",
            ],
            conflicting_spans=[],
        )

    # similarity ผ่านเกณฑ์ → เรียก Qwen จริง (ไม่ gate)
    vd = run_qwen_compare(query, content)
    nice_metric = "vector" if metric == "vec" else "bow"
    vd.reasons = [f"{nice_metric} similarity {sim:.3f} ≥ threshold"] + (
        vd.reasons or []
    )
    return vd


@app.post("/api/verify", response_model=VerifyResponse)
def api_verify(req: VerifyRequest):
    # 1) ดึง top-k ด้วย retriever (vector-first)
    results = retriever.search(req.query, k=req.k)
    results = [_ensure_url(r) for r in results]

    # 2) เกณฑ์ similarity สำหรับส่งเข้า Qwen
    thresholds = {
        "vec": float(os.getenv("VEC_MIN_SIM", "0.15")),
        "bow": float(os.getenv("BOW_MIN_SIM", "0.15")),
    }
    metric = os.getenv("SIM_METRIC", "vec")  # retriever นี้เป็นเวกเตอร์ล้วน

    # 3) เรียก Qwen แบบขนาน
    max_workers = int(os.getenv("QWEN_WORKERS", "4"))
    max_workers = max(1, min(max_workers, len(results)))

    verdicts: List[CompareVerdict] = [None] * len(results)  # type: ignore
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        future_map = {
            ex.submit(
                _compare_worker,
                req.query,
                r.get("content") or "",
                float(r.get("score") or 0.0),
                metric,
                thresholds,
            ): idx
            for idx, r in enumerate(results)
        }
        for fut in as_completed(future_map):
            idx = future_map[fut]
            verdicts[idx] = fut.result()

    # ย่อผลสำหรับ unrelated (ลบ conflicts + เก็บเหตุผลสั้น ๆ)
    verdicts = simplify_unrelated(verdicts)

    # 4) Time-aware guard
    verdicts_adj, tg_meta = apply_time_guard(req.query, results, verdicts)

    per: List[PerResultAnalysis] = [
        PerResultAnalysis(row_id=results[i]["row_id"], same_story_badge=verdicts_adj[i])
        for i in range(len(results))
    ]

    # 5) ใช้ตัวสรุปแบบ weighted + ตัดสิน banner + ความน่าเชื่อถือ
    nli, nli_meta = nli_summary_weighted(
        per_results=[v for v in verdicts_adj if v is not None],  # type: ignore
        results=results,
    )
    cred_base = credibility_from_scores(nli.scores)

    # 5.1 ปรับด้วย evidence: same+real (บวก) / contradiction (ลบ) — “นิดหน่อย” ไม่การันตี
    adj_delta, adj_meta = evidence_adjustment(
        per_results=[v for v in verdicts_adj if v is not None],  # type: ignore
        results=results,
        nli_meta=nli_meta,
    )
    cred = apply_cred_adjust(cred_base, adj_delta)

    # 6) สร้าง banner ให้สอดคล้องกับ credibility เสมอ
    banner_text = f"คะแนนความน่าเชื่อถือ {cred['score']}% — {cred['label']}"

    # time guard override
    if tg_meta.get("time_guard") and tg_meta.get("checked", 0):
        if tg_meta.get("mismatched", 0) >= max(1, tg_meta.get("checked", 0) // 2):
            banner_text = "ข้อมูลคนละช่วงเวลา (ต่างวัน) — โปรดตรวจวันที่ใน claim และข่าวอ้างอิง"

    # ถ้าไม่โดน time guard ทับ ให้เติมสัญญาณขัดแย้ง (เพื่อ UI เข้าใจง่าย) แต่ยังคงตัวเลขเดียวกัน
    if "คนละช่วงเวลา" not in banner_text:
        if nli_meta.get("any_contra_high") or (
            nli_meta.get("contra_share", 0.0) >= CONTRA_SHARE_MIN
        ):
            banner_text = f"พบสัญญาณขัดแย้งกับข่าวอ้างอิง • ความน่าเชื่อถือ {cred['score']}%"

    return {
        "query": req.query,
        "results": results,
        "per_result": per,
        "nli_summary": nli,
        "credibility": cred,  # UI ควรใช้ฟิลด์นี้ลงหลอดโดยตรง
        "cred_adjust_meta": adj_meta,  # debug ได้ว่าบวก/ลบเพราะอะไร
        "banner": {"level": "info", "text": banner_text},
        "model": "vector-first+qwen",
    }


# ========= เพิ่ม /api/refs เพื่อคืนลิงก์ตรงตาม row_id (กัน 404) =========
@app.post("/api/refs")
def api_refs(body: Dict[str, Any] = Body(...)):
    # รองรับ { "rows": [row_id, ...] } หรือ { "ids": [...] } หรือ { "row_ids": [...] }
    ids = body.get("rows") or body.get("ids") or body.get("row_ids") or []
    out = []
    for rid in ids:
        url = _url_from_meta_by_row_id(rid) or None
        out.append({"row_id": rid, "url": url})
    return {"items": out}
