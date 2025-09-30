# src/scrapers/khm_feed_scraper.py
# -*- coding: utf-8 -*-
"""
KBN category scraper with built-in defaults.
Exports CSV with 6 columns: title, content, published_date, source, link, label
"""

import argparse
import csv
import hashlib
import re
import time
from datetime import datetime, timezone
from urllib.parse import urljoin
import requests
from bs4 import BeautifulSoup

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/123.0.0.0 Safari/537.36"
)

# --- Khmer unicode & mojibake heuristics ---
_KH_START, _KH_END = 0x1780, 0x17FF
_SUSPECT_CHARS = set("·ûüîïÄÖóêÇåÛÏÔËØðñþÝý")


def log(msg, level="INFO"):
    print(f"[{level}] {msg}")


def clean_khmer_dots(text: str) -> str:
    """แก้จุด '.' ที่แทรกกลางระหว่างอักษรเขมร เช่น ក្រ.ោย -> ក្រោย"""
    if not text:
        return text
    return re.sub(r"([\u1780-\u17FF])\.([\u1780-\u17FF])", r"\1\2", text)


def is_mojibake(s: str) -> bool:
    """กรองข้อความเพี้ยน เช่น ลวดลาย ·û…"""
    if not s:
        return True
    n = len(s)
    if n == 0:
        return True
    kh = sum(1 for ch in s if _KH_START <= ord(ch) <= _KH_END)
    suspect = sum(1 for ch in s if ch in _SUSPECT_CHARS)
    # ถ้าตัวอักษรต้องสงสัยเยอะ แต่แทบไม่มีอักษรเขมร ให้ถือว่าเพี้ยน
    if suspect / n > 0.03 and kh < max(5, int(n * 0.02)):
        return True
    # ลาย '·' เยอะผิดปกติ
    if s.count("·") / n > 0.05:
        return True
    return False


def normalize_spaces(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def get_soup(url: str) -> BeautifulSoup | None:
    try:
        resp = requests.get(url, timeout=25, headers={"User-Agent": UA})
        resp.raise_for_status()
        return BeautifulSoup(resp.content, "html.parser")
    except Exception as e:
        log(f"cannot fetch {url}: {e}", "WARNING")
        return None


def extract_post_id(link: str) -> str:
    m = re.search(r"/archives/(\d+)", link)
    if m:
        return m.group(1)
    return hashlib.md5(link.encode("utf-8")).hexdigest()


def normalize_title(t: str) -> str:
    t = normalize_spaces(t)
    t = clean_khmer_dots(t)
    return t


def fetch_article(link: str, clean_dot: bool = True) -> tuple[str, str, str]:
    soup = get_soup(link)
    if soup is None:
        return "", "", ""

    # title
    title = ""
    h1 = soup.find("h1")
    if h1:
        title = h1.get_text(strip=True)

    # content
    content = ""
    container = (
        soup.select_one("div.td-post-content")
        or soup.select_one("article")
        or soup.select_one("div.elementor-widget-container")
        or soup.select_one("div.entry-content")
    )
    if container:
        content = container.get_text(" ", strip=True)

    # published_date
    published_date = ""
    mt = soup.find("meta", {"property": "article:published_time"})
    if mt and mt.get("content"):
        published_date = mt["content"]
    else:
        t = soup.find("time")
        if t and t.get("datetime"):
            published_date = t["datetime"]

    if clean_dot:
        title = clean_khmer_dots(title)
        content = clean_khmer_dots(content)

    # ทำให้ content เป็น single line สำหรับ CSV
    content = normalize_spaces(content)

    return title, content, published_date


def page_url(category_url: str, index: int) -> str:
    base = category_url
    if not base.endswith("/"):
        base += "/"
    return urljoin(base, f"page/{index}")


def extract_article_links(list_url: str, container_selector: str | None) -> list[str]:
    soup = get_soup(list_url)
    if soup is None:
        return []

    roots = []
    if container_selector:
        roots = soup.select(container_selector)
        if not roots:
            # ถ้า selector ที่กำหนดไม่เจอ ลองทั้งหน้า
            roots = [soup]
    else:
        roots = [soup]

    links = []
    # KBN category ปกติมีทั้งรูป/หัวข้อในบล็อกโมดูล
    for root in roots:
        for a in root.select(
            "h3.entry-title a, .td-module-thumb a, .td-image-container a"
        ):
            href = a.get("href")
            if href and href.startswith("https://kbn.news/archives/"):
                links.append(href)

    # unique
    uniq, seen = [], set()
    for l in links:
        if l not in seen:
            uniq.append(l)
            seen.add(l)
    return uniq


def run_scraper(
    category_url,
    out,
    pages=1,
    sleep=1.0,
    min_length=200,
    clean_kh_dot=True,
    list_container=None,
):
    rows = []
    seen_ids, seen_titles = set(), set()

    for i in range(1, pages + 1):
        list_url = page_url(category_url, i)
        log(f"Fetching category page: {list_url}")

        links = extract_article_links(list_url, list_container)
        if not links:
            log(f"No articles found at {list_url}", "WARNING")
            continue

        for link in links:
            pid = extract_post_id(link)
            if pid in seen_ids:
                continue

            title, content, pubdate = fetch_article(link, clean_kh_dot)

            # กรอง mojibake
            if is_mojibake(title) or is_mojibake(content):
                log(f"Skip mojibake: {link}", "INFO")
                continue

            if not content or len(content) < min_length:
                log(f"No content / too short: {link}", "WARNING")
                continue

            ntitle = normalize_title(title)
            if ntitle in seen_titles:
                continue

            row = {
                "title": ntitle,
                "content": content.strip(),
                "published_date": pubdate or "",
                "source": "kbn.news",
                "link": link,
                "label": "unlabeled",
            }
            rows.append(row)
            seen_ids.add(pid)
            seen_titles.add(ntitle)

            log(f"Appended: {ntitle[:60]}...")
            time.sleep(sleep)

    fieldnames = ["title", "content", "published_date", "source", "link", "label"]
    # เขียนเป็น CSV (comma) ไม่ใช่ TSV
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            delimiter=",",
            quotechar='"',
            quoting=csv.QUOTE_MINIMAL,
            escapechar="\\",
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    log(f"Scraping done. Written={len(rows)} → {out}")


if __name__ == "__main__":
    # ค่าเริ่มต้นสำหรับรันง่าย ๆ
    DEFAULTS = {
        # หมวด "ព័ត៌មានជាតិ"
        "category_url": "https://kbn.news/archives/category/%e1%9e%82%e1%9f%92%e1%9e%9a%e1%9f%84%e1%9f%87%e1%9e%90%e1%9f%92%e1%9e%93%e1%9e%b6%e1%9e%80%e1%9f%8b%e1%9e%85%e1%9e%9a%e1%9e%b6%e1%9e%85%e1%9e%9a",
        "out": "./data/raw/IDK/kbn_raw.csv",  # <- CSV
        "pages": 5,
        "sleep": 1.0,
        "min_length": 400,
        "clean_kh_dot": True,
        # กล่องข่าวหลักของหน้าหมวด (เลือกกว้างไว้ให้ครอบคลุมธีม KBN)
        # ถ้าคุณมี selector เฉพาะเจาะจงกว่านี้ ใส่แทนได้เลย
        "list_container": (
            "div.td-ss-main-content, "
            "#td-outer-wrap .td-ss-main-content, "
            "div.td-main-content-wrap"
        ),
    }
    run_scraper(**DEFAULTS)
