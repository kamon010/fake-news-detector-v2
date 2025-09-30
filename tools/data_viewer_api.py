# tools/data_viewer_api.py
# -*- coding: utf-8 -*-
"""
Simple FastAPI app สำหรับเสิร์ฟหน้า viewer และ API สำหรับอ่าน CSV ข่าว
- รองรับไฟล์ผลลัพธ์ pipeline ใหม่: khm_news.csv (title, content, link, source, published_date, scraped_date)
- Query params:
    q           : ค้นหาใน title/content (case-insensitive)
    source      : กรองตามแหล่งข่าว (exact)
    date_from   : กรอง published_date ตั้งแต่ (ISO 8601 เช่น 2025-09-01 หรือ 2025-09-01T00:00:00Z)
    date_to     : กรอง published_date ถึง (inclusive)
    offset      : เพจิเนชัน (เริ่มที่ 0)
    limit       : จำนวนสูงสุด (1..2000)
    sort        : "published_date:desc|asc" หรือ "scraped_date:desc|asc" (เริ่มต้น=published_date:desc)

Endpoint เพิ่มเติม:
- /api/sources : รายชื่อแหล่งข่าวและจำนวนข่าวต่อแหล่ง
- /health      : สถานะไฟล์/ขนาด/เส้นทาง
- /            : เสิร์ฟ HTML viewer (ตั้งค่า KHM_HTML)
- /static      : เสิร์ฟ static (CSS/JS) จากโฟลเดอร์ src/web

ENV:
- KHM_CSV  (ดีฟอลต์: <project_root>/data/raw/IDK/khm_news.csv)
- KHM_HTML (ดีฟอลต์: <project_root>/src/web/data_viewer.html)  # ใช้ไฟล์เดิมได้
"""

import os
import csv
from typing import List, Dict, Any, Tuple, Optional
from datetime import datetime
from functools import lru_cache

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# -------------------- CONFIG --------------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))  # project root

CSV_FILE = os.getenv(
    "KHM_CSV",
    os.path.join(BASE_DIR, "data", "raw", "IDK", "khm_news.csv"),
)

HTML_FILE = os.getenv(
    "KHM_HTML",
    os.path.join(BASE_DIR, "src", "web", "data_viewer.html"),
)

STATIC_DIR = os.path.join(BASE_DIR, "src", "web")

# -------------------- APP --------------------
app = FastAPI(title="KHM News Viewer API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "HEAD", "OPTIONS"],
    allow_headers=["*"],
)

if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# -------------------- helpers --------------------
def _norm(s: str) -> str:
    return " ".join((s or "").split())


def _parse_dt(s: str) -> Optional[datetime]:
    if not s:
        return None
    # รับทั้งวันที่ล้วน และ ISO-8601 พร้อมเวลา/โซน
    for fmt in (
        "%Y-%m-%d",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%d %H:%M:%S",
    ):
        try:
            return datetime.strptime(s, fmt)
        except Exception:
            continue
    # fallback: ลองให้ datetime.fromisoformat (รองรับบางรูปแบบ)
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def _row_to_obj(r: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "title": _norm(r.get("title") or ""),
        "content": _norm(r.get("content") or ""),
        "link": _norm(r.get("link") or ""),
        "source": _norm(r.get("source") or ""),
        "published_date": _norm(r.get("published_date") or ""),
        "scraped_date": _norm(r.get("scraped_date") or ""),
    }


def _load_csv_rows_uncached(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        need_cols = {"title", "content", "link", "source", "published_date"}
        have_cols = set(reader.fieldnames or [])
        missing = need_cols - have_cols
        if missing:
            raise ValueError(f"CSV header missing columns: {sorted(missing)}")

        for r in reader:
            rows.append(_row_to_obj(r))
    return rows


# --- simple cache: reload only when file mtime changed ---
_cache_data: List[Dict[str, Any]] = []
_cache_stats: Tuple[str, float] = ("", 0.0)  # (path, mtime)


def _load_csv_rows(path: str) -> List[Dict[str, Any]]:
    global _cache_data, _cache_stats
    try:
        mtime = os.path.getmtime(path)
    except FileNotFoundError:
        raise

    if _cache_stats[0] == path and _cache_stats[1] == mtime and _cache_data:
        return _cache_data

    rows = _load_csv_rows_uncached(path)
    _cache_data = rows
    _cache_stats = (path, mtime)
    return rows


def _filter_rows(
    rows: List[Dict[str, Any]],
    q: str,
    source: str,
    date_from: Optional[str],
    date_to: Optional[str],
) -> List[Dict[str, Any]]:
    out = rows

    # source
    if source and source.strip():
        s = source.strip()
        out = [r for r in out if r.get("source") == s]

    # search q
    qn = (q or "").strip().lower()
    if qn:
        out = [
            r
            for r in out
            if qn in (r.get("title") or "").lower()
            or qn in (r.get("content") or "").lower()
        ]

    # date range on published_date
    df = _parse_dt(date_from.strip()) if date_from else None
    dt = _parse_dt(date_to.strip()) if date_to else None
    if df or dt:

        def in_range(r: Dict[str, Any]) -> bool:
            pd = _parse_dt(r.get("published_date") or "")
            if not pd:
                return False
            if df and pd < df:
                return False
            if dt and pd > dt:
                return False
            return True

        out = [r for r in out if in_range(r)]

    return out


def _sort_rows(rows: List[Dict[str, Any]], sort: str) -> List[Dict[str, Any]]:
    key = "published_date"
    reverse = True
    if sort:
        try:
            k, order = sort.split(":")
            key = k if k in {"published_date", "scraped_date"} else "published_date"
            reverse = order.lower() != "asc"
        except Exception:
            pass

    def key_fn(r: Dict[str, Any]):
        d = _parse_dt(r.get(key) or "")
        return d or datetime.min

    return sorted(rows, key=key_fn, reverse=reverse)


# -------------------- ROUTES --------------------
@app.get("/")
def root():
    """เสิร์ฟไฟล์ HTML viewer"""
    if os.path.exists(HTML_FILE):
        return FileResponse(HTML_FILE, media_type="text/html")
    return HTMLResponse(
        f"""
        <!doctype html><meta charset="utf-8">
        <title>KHM Viewer</title>
        <h1>ไม่พบไฟล์ HTML</h1>
        <p>ตั้งค่า <code>KHM_HTML</code> หรือวางไฟล์ viewer ที่ <code>{os.path.join(BASE_DIR, "src", "web")}</code></p>
        """,
        status_code=200,
    )


@app.get("/api/data")
def get_data(
    q: str = Query("", description="คำค้นหาใน title/content"),
    source: str = Query("", description="กรองแหล่งข่าว"),
    date_from: str = Query("", description="YYYY-MM-DD หรือ ISO 8601"),
    date_to: str = Query("", description="YYYY-MM-DD หรือ ISO 8601"),
    offset: int = Query(0, ge=0, description="offset สำหรับเพจิเนชัน"),
    limit: int = Query(200, ge=1, le=2000, description="จำนวนสูงสุด"),
    sort: str = Query(
        "published_date:desc", description="published_date|scraped_date : asc|desc"
    ),
):
    """
    อ่านข้อมูลจาก CSV แล้วส่งออกเป็น JSON พร้อมกรอง/เพจิเนชัน/เรียงลำดับ
    """
    try:
        if not os.path.exists(CSV_FILE):
            return JSONResponse({"error": f"ไม่พบไฟล์ CSV: {CSV_FILE}"}, status_code=404)

        rows = _load_csv_rows(CSV_FILE)

        # filter
        rows = _filter_rows(
            rows, q=q, source=source, date_from=date_from, date_to=date_to
        )

        total = len(rows)

        # sort
        rows = _sort_rows(rows, sort=sort)

        # paginate
        rows = rows[offset : offset + limit]

        return {
            "rows": rows,
            "count": len(rows),
            "total": total,
            "offset": offset,
            "limit": limit,
        }

    except Exception as ex:
        import traceback

        print("[/api/data ERROR]\n" + traceback.format_exc())
        return JSONResponse({"error": str(ex)}, status_code=500)


@app.get("/api/sources")
def list_sources():
    """
    คืนรายการแหล่งข่าวที่มี และจำนวนข่าวต่อแหล่ง (เพื่อทำ dropdown/filter ฝั่งหน้าเว็บ)
    """
    try:
        if not os.path.exists(CSV_FILE):
            return JSONResponse({"error": f"ไม่พบไฟล์ CSV: {CSV_FILE}"}, status_code=404)

        rows = _load_csv_rows(CSV_FILE)
        agg: Dict[str, int] = {}
        for r in rows:
            s = r.get("source") or ""
            agg[s] = agg.get(s, 0) + 1

        items = [
            {"source": k, "count": v}
            for k, v in sorted(agg.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
        return {"sources": items, "total_sources": len(items), "total_rows": len(rows)}
    except Exception as ex:
        import traceback

        print("[/api/sources ERROR]\n" + traceback.format_exc())
        return JSONResponse({"error": str(ex)}, status_code=500)


@app.get("/health")
def health():
    ok = os.path.exists(CSV_FILE)
    size = os.path.getsize(CSV_FILE) if ok else 0
    return {
        "ok": ok,
        "csv": CSV_FILE,
        "csv_size": size,
        "html": HTML_FILE,
        "static_dir": STATIC_DIR,
    }
