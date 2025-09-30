# -*- coding: utf-8 -*-
"""
Translate RAW Khmer news CSV → Thai via OpenAI-compatible (Qwen on Ollama/vLLM)
Input (RAW CSV): title_raw, content_raw, link, source, published_date, scraped_date
Output (FINAL CSV): title, content, link, source, published_date, scraped_date
"""

from __future__ import annotations

import os
import csv
import sys
import time
import argparse
import logging
from typing import List, Dict
from datetime import datetime, timezone

import requests

# ---------- logging ----------
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("khm_translate")

# ---------- env ----------
QWEN_API_BASE = os.getenv("QWEN_API_BASE", "http://127.0.0.1:11434").rstrip("/")
QWEN_API_KEY = os.getenv("QWEN_API_KEY", "")
QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen2.5:7b-instruct")
QWEN_TIMEOUT = int(os.getenv("QWEN_TIMEOUT", "90"))

FINAL_FIELDS = [
    "title",
    "content",
    "link",
    "source",
    "published_date",
    "scraped_date",
]


# ---------- utils ----------
def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def healthcheck_models() -> list[str]:
    url = f"{QWEN_API_BASE}/v1/models"
    r = requests.get(url, timeout=10)
    r.raise_for_status()
    data = r.json()
    models = [m.get("id") for m in data.get("data", []) if isinstance(m, dict)]
    return [m for m in models if m]


def healthcheck_chat() -> None:
    """Do a tiny round-trip chat to ensure the endpoint really works."""
    url = f"{QWEN_API_BASE}/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if QWEN_API_KEY:
        headers["Authorization"] = f"Bearer {QWEN_API_KEY}"
    payload = {
        "model": QWEN_MODEL,
        "messages": [{"role": "user", "content": "ping"}],
        "temperature": 0,
        "max_tokens": 8,
    }
    r = requests.post(url, headers=headers, json=payload, timeout=15)
    r.raise_for_status()
    _ = r.json()  # just ensure parseable


def qwen_chat(messages: list[dict], max_retries: int = 2, backoff: float = 2.0) -> str:
    url = f"{QWEN_API_BASE}/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if QWEN_API_KEY:
        headers["Authorization"] = f"Bearer {QWEN_API_KEY}"
    payload = {
        "model": QWEN_MODEL,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 1200,
    }

    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=QWEN_TIMEOUT)
            r.raise_for_status()
            data = r.json()
            # be defensive about structure
            ch = (data.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            content = (msg.get("content") or "").strip()
            if not content:
                raise ValueError("empty content from model")
            return content
        except Exception as e:
            last_err = e
            if attempt < max_retries:
                sleep_s = backoff * (2**attempt)
                logger.warning(
                    "Qwen call failed (%s). Retry in %.1fs",
                    e.__class__.__name__,
                    sleep_s,
                )
                time.sleep(sleep_s)
    raise RuntimeError(f"Qwen failed after retries: {last_err}")


def translate_row(title_raw: str, content_raw: str) -> tuple[str, str]:
    system = (
        "You are a professional Thai news translator. "
        "Translate the following news title and body into natural Thai; keep it faithful and concise. "
        "Keep named entities precise. Do NOT add opinions or extra facts. "
        "If the input is already Thai, return it as-is."
    )
    # keep payload moderate
    user = f"# TITLE\n{title_raw}\n\n# TEXT\n{(content_raw or '')[:4000]}"
    out = qwen_chat(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
    )
    lines = out.splitlines()
    if not lines:
        return out, out
    th_title = " ".join(lines[0].split())
    th_content = " ".join("\n".join(lines[1:]).split()) if len(lines) > 1 else th_title
    return th_title, th_content or th_title


def read_final_links(path: str) -> set[str]:
    exists: set[str] = set()
    if not os.path.exists(path):
        return exists
    try:
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                link = (row.get("link") or "").strip()
                if link:
                    exists.add(link)
    except Exception as e:
        logger.warning("Could not read existing final CSV: %s", e)
    return exists


def append_final(path: str, rows: list[dict]) -> int:
    new_file = not os.path.exists(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=FINAL_FIELDS)
        if new_file:
            writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return len(rows)


def append_errors(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    fields = ["when", "source", "link", "title_raw", "reason"]
    new_file = not os.path.exists(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        if new_file:
            writer.writeheader()
        for r in rows:
            writer.writerow(r)


# ---------- main ----------
def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Translate RAW Khmer CSV to Thai (Qwen)")
    ap.add_argument("--in", dest="inp", required=True, help="RAW CSV path")
    ap.add_argument(
        "--out", dest="out", required=True, help="FINAL CSV path (khm_news.csv)"
    )
    ap.add_argument(
        "--error-log", default=None, help="Error CSV path (default: alongside output)"
    )
    ap.add_argument(
        "--batch-size", type=int, default=50, help="How many rows to write per batch"
    )
    ap.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="Sleep seconds between requests (rate limit)",
    )
    args = ap.parse_args(argv)

    # Healthcheck
    try:
        models = healthcheck_models()
        if QWEN_MODEL not in models:
            logger.error("Model '%s' not found. Available: %s", QWEN_MODEL, models)
            return 2
        healthcheck_chat()
    except Exception as e:
        logger.error("Healthcheck failed: %s", e)
        return 2

    final_seen = read_final_links(args.out)
    err_path = args.error_log or os.path.join(
        os.path.dirname(os.path.abspath(args.out)), "khm_error_log.csv"
    )

    written = 0
    skipped = 0
    processed = 0

    # Work buffers to ensure we flush on interrupt
    batch: list[dict] = []
    err_rows: list[dict] = []

    def flush():
        nonlocal written, batch, err_rows
        if batch:
            written += append_final(args.out, batch)
            batch.clear()
        if err_rows:
            append_errors(err_path, err_rows)
            err_rows.clear()

    try:
        with open(args.inp, "r", encoding="utf-8-sig", newline="") as f:
            rdr = csv.DictReader(f)
            rows = list(rdr)
    except Exception as e:
        logger.error("Failed to open RAW CSV: %s", e)
        return 2

    total = len(rows)
    logger.info("Starting translation: %d row(s)", total)

    try:
        for idx, row in enumerate(rows, start=1):
            link = (row.get("link") or "").strip()
            if link and link in final_seen:
                continue

            title_raw = (row.get("title_raw") or "").strip()
            content_raw = (row.get("content_raw") or "").strip()
            source = (row.get("source") or "").strip()
            published_date = (row.get("published_date") or "").strip()
            scraped_date = (row.get("scraped_date") or "").strip()

            preview = (title_raw or content_raw)[:60].replace("\n", " ")
            logger.info(
                "[%-4d/%-4d] Translating from %s — %s",
                idx,
                total,
                (source or "-"),
                preview,
            )

            try:
                th_title, th_content = translate_row(title_raw, content_raw)
                batch.append(
                    {
                        "title": th_title,
                        "content": th_content,
                        "link": link,
                        "source": source,
                        "published_date": published_date,
                        "scraped_date": scraped_date,
                    }
                )
                if link:
                    final_seen.add(link)
            except Exception as ex:
                skipped += 1
                short = str(ex).split("\n", 1)[0][:200]
                err_rows.append(
                    {
                        "when": utc_now_iso(),
                        "source": source,
                        "link": link,
                        "title_raw": (title_raw or "")[:200],
                        "reason": f"Qwen fail: {short}",
                    }
                )
                logger.error("[%-4d/%-4d] Skip: %s", idx, total, short)

            processed += 1

            if len(batch) >= args.batch_size:
                flush()
                logger.info(
                    "Flushed batch. written=%d, skipped=%d so far", written, skipped
                )

            if args.sleep > 0:
                time.sleep(args.sleep)

        # final flush
        flush()
        logger.info(
            "Translate done. processed=%d, written=%d, skipped=%d → %s",
            processed,
            written,
            skipped,
            args.out,
        )
        return 0

    except KeyboardInterrupt:
        logger.warning("Interrupted by user! Flushing in-memory batches before exit…")
        flush()
        logger.info(
            "Partial result saved. written=%d, skipped=%d → %s",
            written,
            skipped,
            args.out,
        )
        return 130  # 128 + SIGINT


if __name__ == "__main__":
    raise SystemExit(main())
