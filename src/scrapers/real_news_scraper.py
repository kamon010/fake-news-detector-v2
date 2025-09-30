import feedparser
import pandas as pd
import requests
from bs4 import BeautifulSoup
from bs4.element import Tag
import time, random, logging, re, json
from datetime import datetime, timedelta, timezone
from urllib.parse import urljoin, urlparse
from typing import List, Dict, Optional
from pathlib import Path
import yaml
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from dateutil import parser as dtparser, tz

# ---------- Common helpers ----------
COMMON_JUNK_SELECTORS = [
    "nav",
    "footer",
    "header",
    "aside",
    "iframe",
    "script",
    "style",
    '[class*="breadcrumb"]',
    '[class*="byline"]',
    '[class*="author"]',
    '[class*="credit"]',
    '[class*="meta"]',
    '[class*="source"]',
    '[class*="share"]',
    '[class*="social"]',
    '[class*="follow"]',
    '[class*="related"]',
    '[id*="related"]',
    '[class*="tag"]',
    '[class*="comment"]',
    '[id*="comment"]',
    '[class*="advert"]',
    '[class*="ads"]',
    '[id*="ads"]',
]

SOCIAL_DOMAINS = [
    "facebook.com",
    "twitter.com",
    "x.com",
    "youtube.com",
    "tiktok.com",
    "line.me",
    "line.biz",
    "instagram.com",
    "ig.me",
]
SOCIAL_PLATFORMS = [
    "facebook",
    "twitter",
    "x (twitter)",
    "x.com",
    "youtube",
    "tiktok",
    "line official account",
    "line",
    "instagram",
    "ig",
]
READMORE_PATTERNS = [
    r"^\s*อ่านเนื้อหาทั้งหมด\s*คลิกที่นี่\s*$",
    r"^\s*อ่านต่อ\s*$",
    r"^\s*read\s*more\s*$",
]


def purge_junk(soup: BeautifulSoup):
    for sel in COMMON_JUNK_SELECTORS:
        for el in soup.select(sel):
            el.decompose()


def _normalize_text_for_match(s: str) -> str:
    if not s:
        return ""
    s = s.replace("\xa0", " ")
    raw = s.strip()
    looks_like_url = bool(re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw))
    looks_like_html = ("<" in raw) or ("&" in raw and ";" in raw)
    if looks_like_html and not looks_like_url:
        s = BeautifulSoup(raw, "html.parser").get_text(" ", strip=True)
    else:
        s = raw
    return re.sub(r"\s+", " ", s)


def _count_social_tokens(s: str) -> int:
    l = s.lower()
    l = (
        l.replace("you tube", "youtube")
        .replace("face book", "facebook")
        .replace("insta gram", "instagram")
    )
    return sum(1 for t in SOCIAL_PLATFORMS if t in l)


def _is_social_line_conservative(line: str) -> bool:
    n = _normalize_text_for_match(line)
    return _count_social_tokens(n) >= 2 or bool(
        re.search(r"\b(YOUTUBE|TIKTOK|OFFICIAL\s+ACCOUNT|@INNNEWS)\b", n, re.I)
    )


def strip_noise_text(text: str) -> str:
    if not text:
        return ""
    lines = [re.sub(r"\s+", " ", l).strip() for l in text.splitlines()]
    kept = []
    for i, line in enumerate(lines):
        if any(re.match(p, line, re.I) for p in READMORE_PATTERNS):
            continue
        if _is_social_line_conservative(line):
            prev_len = len(lines[i - 1]) if i - 1 >= 0 else 0
            next_len = len(lines[i + 1]) if i + 1 < len(lines) else 0
            if prev_len < 50 and next_len < 50:
                continue
        if len(line) < 3:
            continue
        kept.append(line)
    return re.sub(r"(\n){3,}", "\n\n", "\n".join(kept)).strip()


def _replace_br_with_newline(node: BeautifulSoup):
    for br in node.find_all("br"):
        br.replace_with("\n")


def _remove_trailing_social_block(text: str) -> str:
    if not text:
        return text
    norm = text.replace("\xa0", " ")
    patterns = [
        r"(ติดตาม\s+เนื้อหาดีๆ.*?(Facebook\s*:.*?(Twitter|Youtube|YouTube|TikTok|LINE\s*Official\s*Account|@?innnews).*))\s*$",
        r"(Facebook\s*:\s*Twitter\s*:\s*(Youtube|YouTube)\s*:\s*TikTok\s*:\s*LINE\s*Official\s*Account\s*:\s*@?innnews.*)\s*$",
    ]
    for pat in patterns:
        new = re.sub(pat, "", norm, flags=re.I | re.S)
        if new != norm:
            return new.strip()
    tail = norm[-400:]
    m = re.search(
        r"(ติดตาม|facebook|twitter|youtube|tiktok|line\s*official\s*account|@innnews)",
        tail,
        re.I,
    )
    if m:
        cut = len(norm) - len(tail) + m.start()
        return norm[:cut].rstrip()
    return text


def _remove_social_blocks(container: BeautifulSoup):
    for a in container.select("a[href]"):
        href = (a.get("href") or "").lower()
        if any(d in href for d in SOCIAL_DOMAINS):
            blk = (
                a.find_parent(["p", "div", "section", "aside", "li", "ul"]) or a.parent
            )
            if blk and blk is not container:
                blk.decompose()
    for el in list(container.find_all(["p", "div", "section", "aside", "li", "ul"])):
        if _is_social_line_conservative(el.get_text(" ", strip=True)):
            el.decompose()


def _is_ads_node(tag: Tag) -> bool:
    if not isinstance(tag, Tag):
        return False
    cid = (tag.get("id") or "").lower()
    classes = " ".join(tag.get("class", [])).lower()
    return (
        ("ads" in cid)
        or ("ads" in classes)
        or ("advert" in classes)
        or ("p-ads-wrapper" in classes)
        or ("detail-ads" in cid)
    )


# ---------- Extractors ----------
def extract_prachachat(soup: BeautifulSoup) -> Optional[str]:
    purge_junk(soup)
    container = (
        soup.select_one("article .entry-content")
        or soup.select_one(".td-post-content")
        or soup.select_one("article")
    )
    if not container:
        return None
    for junk in container.select(
        '[class*="related"],[class*="tag"],[class*="share"],[id*="comment"],[class*="social"],[class*="follow"]'
    ):
        junk.decompose()
    for a in container.select("a[href]"):
        href = (a.get("href") or "").lower()
        if any(d in href for d in SOCIAL_DOMAINS):
            p = a.find_parent("p") or a.find_parent("div") or a.parent
            if p and p is not container:
                p.decompose()
    _replace_br_with_newline(container)
    paras = [p.get_text("\n", strip=True) for p in container.find_all("p")]
    body = "\n".join(
        [
            _normalize_text_for_match(p)
            for p in paras
            if len(_normalize_text_for_match(p)) > 20
        ]
    )
    body = _remove_trailing_social_block(strip_noise_text(body))
    return body if body and len(body) >= 120 else None


def _collect_paragraphs(container: BeautifulSoup) -> List[str]:
    _remove_social_blocks(container)
    _replace_br_with_newline(container)
    texts = []
    for p in container.find_all("p"):
        t = _normalize_text_for_match(p.get_text("\n", strip=True))
        if t and len(t) > 20 and not _is_social_line_conservative(t):
            texts.append(t)
    return texts


def extract_sanook(soup: BeautifulSoup) -> Optional[str]:
    purge_junk(soup)
    candidates = [
        "article .content",
        "article .sanook-content",
        "article .article__content",
        "article .detail",
        "article .story",
        "article",
        ".content",
        ".sanook-content",
        ".article__content",
        ".detail",
        ".story",
    ]
    container = None
    for css in candidates:
        el = soup.select_one(css)
        if el:
            container = el
            break
    if not container:
        return None
    for junk in container.select(
        '[class*="related"],[class*="tag"],[class*="share"],[id*="comment"],[class*="social"],[class*="follow"],[class*="advert"],[class*="ads"]'
    ):
        junk.decompose()
    texts = _collect_paragraphs(container)
    body = _remove_trailing_social_block(strip_noise_text("\n".join(texts)))
    return body if body and len(body) >= 120 else None


def extract_thairath(soup: BeautifulSoup) -> Optional[str]:
    purge_junk(soup)
    candidates = [
        "article .content",
        "article .article__content",
        "article .detail",
        "article .story",
        "article",
        ".content",
        ".article__content",
        ".detail",
        ".story",
    ]
    container = None
    for css in candidates:
        el = soup.select_one(css)
        if el:
            container = el
            break
    if container:
        for junk in container.select(
            '[class*="related"],[class*="tag"],[class*="share"],[id*="comment"],[class*="social"],[class*="follow"],[class*="advert"],[class*="ads"]'
        ):
            junk.decompose()
        texts = _collect_paragraphs(container)
        body = _remove_trailing_social_block(strip_noise_text("\n".join(texts)))
        if body and len(body) >= 120:
            return body
    paras = []
    for p in soup.find_all("p", limit=60):
        t = _normalize_text_for_match(p.get_text("\n", strip=True))
        if t and len(t) > 20 and not _is_social_line_conservative(t):
            paras.append(t)
    body = _remove_trailing_social_block(strip_noise_text("\n".join(paras)))
    return body if body and len(body) >= 120 else None


SITE_EXTRACTORS = {
    "www.prachachat.net": extract_prachachat,
    "prachachat.net": extract_prachachat,
    "www.sanook.com": extract_sanook,
    "sanook.com": extract_sanook,
    "www.thairath.co.th": extract_thairath,
    "thairath.co.th": extract_thairath,
}


def generic_extract(soup: BeautifulSoup) -> str:
    purge_junk(soup)
    for a in soup.select("a[href]"):
        href = (a.get("href") or "").lower()
        if any(d in href for d in SOCIAL_DOMAINS):
            p = a.find_parent("p") or a.find_parent("div") or a.parent
            if p:
                p.decompose()
    candidates = [
        "article",
        ".article-content",
        ".post-content",
        ".entry-content",
        ".news-content",
        ".story-content",
        ".detail-content",
        ".article-body",
        "main article",
        "main .entry-content",
        ".content",
        ".detail",
        ".story",
    ]
    for css in candidates:
        el = soup.select_one(css)
        if el:
            for junk in el.select(
                '[class*="related"],[class*="tag"],[class*="share"],[id*="comment"],[class*="social"],[class*="follow"],[class*="advert"],[class*="ads"]'
            ):
                junk.decompose()
            _replace_br_with_newline(el)
            paras = [p.get_text("\n", strip=True) for p in el.find_all("p")]
            text = "\n".join(
                [
                    _normalize_text_for_match(p)
                    for p in paras
                    if len(_normalize_text_for_match(p)) > 20
                ]
            )
            text = _remove_trailing_social_block(strip_noise_text(text))
            if len(text) >= 120:
                return text
    paras = [p.get_text("\n", strip=True) for p in soup.find_all("p", limit=40)]
    text = "\n".join(
        [
            _normalize_text_for_match(p)
            for p in paras
            if len(_normalize_text_for_match(p)) > 20
        ]
    )
    return _remove_trailing_social_block(strip_noise_text(text))


# ---------- Scraper ----------
class RealNewsScraper:
    def __init__(
        self, config_path="config/scraper_config.yaml", output_dir="data/raw/real_news"
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = self._load_config(config_path)
        self._setup_logging()

        # 3 แหล่งข่าว
        self.rss_feeds = {
            "ประชาชาติธุรกิจ": ["https://www.prachachat.net/rss/"],
            "สนุกดอทคอม": [
                "https://rssfeeds.sanook.com/rss/feeds/sanook/news.index.xml"
            ],
            "ไทยรัฐออนไลน์": ["https://www.thairath.co.th/rss/news"],
        }

        self.headers = {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "th-TH,th;q=0.9,en-US;q=0.8,en;q=0.7",
            "Accept-Encoding": "gzip, deflate",
            "Connection": "keep-alive",
            "Cache-Control": "no-cache",
        }
        self.session = requests.Session()
        self.session.headers.update(self.headers)
        retry = Retry(
            total=self.config["scraping"].get("max_retries", 2),
            backoff_factor=1.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET", "HEAD"),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

        self.stats = {
            "total_feeds_processed": 0,
            "total_articles_collected": 0,
            "successful_feeds": 0,
            "failed_feeds": 0,
            "sources_stats": {},
            "thai_articles": 0,
            "english_articles": 0,
        }

    def _load_config(self, config_path: str) -> Dict:
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            return {
                "scraping": {
                    "max_articles_per_source": 50,
                    "delay_between_requests": 2,
                    "request_timeout": 15,
                    "max_retries": 2,
                },
                "logging": {"level": "INFO"},
            }

    def _setup_logging(self):
        Path("logs").mkdir(exist_ok=True)
        logging.basicConfig(
            level=getattr(logging, self.config.get("logging", {}).get("level", "INFO")),
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            handlers=[
                logging.FileHandler("logs/real_news_scraper.log", encoding="utf-8"),
                logging.StreamHandler(),
            ],
        )
        self.logger = logging.getLogger(__name__)
        # ลดเสียง logger ของ readability ให้เหลือ ERROR
        rd_logger = logging.getLogger("readability.readability")
        rd_logger.setLevel(logging.ERROR)
        for h in rd_logger.handlers:
            h.setLevel(logging.ERROR)

    def clean_text(self, text: str) -> str:
        if not text:
            return ""
        text = BeautifulSoup(text, "html.parser").get_text(" ")
        text = re.sub(r"http\S+|www\S+|https\S+", "", text)
        text = re.sub(r"\S+@\S+", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        return re.sub(r'[^\u0E00-\u0E7Fa-zA-Z0-9\s.,!?()"\'\-:;]', "", text)

    def _is_thai_content(self, text: str) -> bool:
        if not text:
            return False
        letters = [c for c in text if c.isalpha()]
        if len(letters) < 40:
            return False
        thai = [c for c in letters if "\u0e00" <= c <= "\u0e7f"]
        ratio = len(thai) / len(letters) if letters else 0
        return ratio >= 0.35 and len(thai) >= 40

    def parse_date(self, entry) -> str:
        try:
            for attr in ("published_parsed", "updated_parsed"):
                if hasattr(entry, attr) and getattr(entry, attr):
                    st = getattr(entry, attr)
                    dt_ = datetime(*st[:6], tzinfo=tz.tzutc())
                    return dt_.isoformat()
            for key in ("published", "updated", "dc_date"):
                s = entry.get(key)
                if s:
                    return dtparser.parse(s).astimezone(tz.tzutc()).isoformat()
        except Exception:
            pass
        return datetime.now(tz=tz.tzutc()).isoformat()

    # ---- optional extractors ----
    def _extract_with_readability(self, html: bytes) -> Optional[str]:
        """Readability ต้องการ string: แปลง bytes -> str อย่างระมัดระวัง"""
        try:
            from readability import Document

            # แปลง bytes -> str โดยเดา encoding จาก BeautifulSoup
            if isinstance(html, bytes):
                try:
                    sniff = BeautifulSoup(html, "html.parser")
                    enc = sniff.original_encoding or "utf-8"
                except Exception:
                    enc = "utf-8"
                html_text = html.decode(enc, errors="ignore")
            else:
                html_text = str(html)
            doc = Document(html_text)
            soup = BeautifulSoup(doc.summary(), "html.parser")
            purge_junk(soup)
            text = self.clean_text(strip_noise_text(soup.get_text(" ", strip=True)))
            text = _remove_trailing_social_block(text)
            if len(text) >= 120 and self._is_thai_content(text):
                return text
        except Exception:
            return None
        return None

    def _extract_with_trafilatura(self, url: str) -> Optional[str]:
        try:
            import trafilatura

            downloaded = trafilatura.fetch_url(url)
            if not downloaded:
                return None
            txt = trafilatura.extract(
                downloaded, include_comments=False, include_links=False
            )
            if not txt:
                return None
            txt = _remove_trailing_social_block(self.clean_text(strip_noise_text(txt)))
            if len(txt) >= 120 and self._is_thai_content(txt):
                return txt
        except Exception:
            return None
        return None

    def extract_full_content(self, url: str) -> Optional[str]:
        try:
            r = self.session.get(
                url, timeout=self.config["scraping"]["request_timeout"]
            )
            r.raise_for_status()
            soup = BeautifulSoup(r.content, "html.parser")
            host = (urlparse(url).hostname or "").lower()
            extractor = SITE_EXTRACTORS.get(host)
            if extractor:
                content = extractor(soup)
                content = self.clean_text(content) if content else None
            else:
                content = self.clean_text(generic_extract(soup))
            if not content or len(content) < 120 or not self._is_thai_content(content):
                rd = self._extract_with_readability(r.content)
                if rd:
                    content = rd
            if (
                (not content)
                or len(content) < 120
                or not self._is_thai_content(content)
            ):
                tf = self._extract_with_trafilatura(url)
                if tf:
                    content = tf
            return (
                content
                if content and len(content) >= 120 and self._is_thai_content(content)
                else None
            )
        except Exception as e:
            self.logger.error(f"Error extracting content from {url}: {e}")
            return None

    # ---- RSS ----
    def fetch_rss_feed(self, url: str, source: str) -> List[Dict]:
        arts: List[Dict] = []
        try:
            self.logger.info(f"กำลังดึงข้อมูลจาก {source}: {url}")
            resp = self.session.get(url, timeout=15)
            if resp.status_code != 200:
                self.logger.warning(f"RSS error {resp.status_code}: {url}")
                self.stats["failed_feeds"] += 1
                self.stats["total_feeds_processed"] += 1
                return arts
            feed = feedparser.parse(resp.content)
            if not feed.entries:
                self.logger.warning(f"ไม่พบ entries ใน RSS: {url}")
                self.stats["failed_feeds"] += 1
                self.stats["total_feeds_processed"] += 1
                return arts

            max_articles = self.config["scraping"]["max_articles_per_source"]
            delay = self.config["scraping"]["delay_between_requests"]
            seen = set()
            th_count = 0

            for entry in feed.entries:
                try:
                    title = self.clean_text(entry.get("title", "")).strip()
                    link = (entry.get("link", "") or "").strip()
                    if not title or not link or title in seen:
                        continue
                    seen.add(title)

                    summary = self.clean_text(entry.get("summary", "")).strip()
                    if not self._is_thai_content(title) and not self._is_thai_content(
                        summary
                    ):
                        continue

                    rss_full = None
                    if entry.get("content") and isinstance(entry["content"], list):
                        parts = [
                            self.clean_text(c.get("value", ""))
                            for c in entry["content"]
                            if isinstance(c, dict)
                        ]
                        rss_full = max(parts, key=len) if parts else None

                    if (
                        rss_full
                        and len(rss_full) >= 120
                        and self._is_thai_content(rss_full)
                    ):
                        content = rss_full
                    else:
                        content = self.extract_full_content(link) or summary

                    if (
                        not content
                        or len(content) < 120
                        or not self._is_thai_content(content)
                    ):
                        continue

                    arts.append(
                        {
                            "title": title,
                            "content": content,
                            "link": link,
                            "source": source,
                            "published_date": self.parse_date(entry),
                            "scraped_date": datetime.now(timezone.utc).isoformat(),
                        }
                    )
                    th_count += 1
                    if th_count >= max_articles:
                        break
                    time.sleep(random.uniform(0.5 * delay, 1.0 * delay))
                except Exception as e:
                    self.logger.error(f"Error processing entry from {url}: {e}")
                    continue

            self.stats["successful_feeds"] += 1
            self.stats["thai_articles"] += len(arts)
        except Exception as e:
            self.logger.error(f"Error fetching RSS from {url}: {e}")
            self.stats["failed_feeds"] += 1
        finally:
            self.stats["total_feeds_processed"] += 1
        return arts

    # ---- Aggregate / Save / Utils ----
    def scrape_all_sources(
        self, selected_sources: Optional[List[str]] = None
    ) -> pd.DataFrame:
        all_articles: List[Dict] = []
        feeds = (
            self.rss_feeds
            if not selected_sources
            else {k: v for k, v in self.rss_feeds.items() if k in selected_sources}
        )
        self.logger.info(f"เริ่มรวบรวมข้อมูลจาก {len(feeds)} แหล่งข่าวไทย")

        for source, urls in feeds.items():
            self.logger.info(f"กำลังประมวลผล: {source}")
            bucket = []
            for u in urls:
                try:
                    bucket.extend(self.fetch_rss_feed(u, source))
                    time.sleep(random.uniform(2, 4))
                except Exception as e:
                    self.logger.error(f"Error with {source} - {u}: {e}")
            self.stats["sources_stats"][source] = len(bucket)
            all_articles.extend(bucket)
            self.logger.info(f"รวบรวมได้ {len(bucket)} บทความภาษาไทยจาก {source}")
            time.sleep(random.uniform(3, 6))

        df = pd.DataFrame(all_articles)
        if not df.empty:
            orig = len(df)
            if "link" in df.columns:
                df["link_norm"] = (
                    df["link"]
                    .fillna("")
                    .str.strip()
                    .str.lower()
                    .str.replace(r"/+$", "", regex=True)
                )
                df = df.drop_duplicates(subset=["link_norm"], keep="first")
            df = df.drop_duplicates(subset=["title", "source"], keep="first")
            dup = orig - len(df)
            if dup > 0:
                self.logger.info(f"ลบข้อมูลซ้ำในรอบนี้: {dup} รายการ")
        self.stats["total_articles_collected"] = len(df)
        self.logger.info(f"รวบรวมข่าวภาษาไทยทั้งหมด (รอบนี้): {len(df)} บทความ")
        return df

    def save_data(
        self, df: pd.DataFrame, master_path: str = "data/raw/real_news/real_news.csv"
    ) -> Optional[Path]:
        """รวมข่าวใหม่เข้ามาสเตอร์ไฟล์เดียว (data/raw/real_news/real_news.csv) พร้อม feedback เพิ่ม/ข้ามซ้ำ"""
        if df.empty:
            self.logger.warning("ไม่มีข้อมูลให้บันทึก")
            return None

        keep_cols = [
            "title",
            "content",
            "link",
            "source",
            "published_date",
            "scraped_date",
        ]
        df = df[[c for c in keep_cols if c in df.columns]].copy()

        # keys สำหรับ dedupe
        df["link_norm"] = (
            df["link"]
            .fillna("")
            .str.strip()
            .str.lower()
            .str.replace(r"/+$", "", regex=True)
        )
        df["key_fallback"] = (
            df["title"].fillna("").str.strip()
            + "|"
            + df["source"].fillna("").str.strip()
        ).str.lower()
        df["dupe_key"] = df["link_norm"].where(
            df["link_norm"].ne(""), df["key_fallback"]
        )

        master_path = Path(master_path)
        log_dir = master_path.parent / "logs"
        master_path.parent.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)

        # โหลดเดิม (ถ้ามี)
        old = None
        if master_path.exists() and master_path.stat().st_size > 0:
            try:
                old = pd.read_csv(master_path)
            except pd.errors.EmptyDataError:
                old = None

        if old is not None and not old.empty:
            # เตรียมคีย์ให้ไฟล์เดิม
            for col in keep_cols:
                if col not in old.columns:
                    old[col] = ""
            if "link_norm" not in old.columns:
                old["link_norm"] = (
                    old["link"]
                    .fillna("")
                    .str.strip()
                    .str.lower()
                    .str.replace(r"/+$", "", regex=True)
                )
            if "key_fallback" not in old.columns:
                old["key_fallback"] = (
                    old["title"].fillna("").str.strip()
                    + "|"
                    + old["source"].fillna("").str.strip()
                ).str.lower()
            old["dupe_key"] = old["link_norm"].where(
                old["link_norm"].ne(""), old["key_fallback"]
            )

            prev_rows = len(old)
            prev_keys = set(old["dupe_key"].tolist())

            new_only = df[~df["dupe_key"].isin(prev_keys)].copy()
            duplicates = len(df) - len(new_only)

            combined = pd.concat(
                [old[keep_cols + ["dupe_key"]], new_only[keep_cols + ["dupe_key"]]],
                ignore_index=True,
            )

            # sort ใหม่ตาม published_date/scraped_date
            if "published_date" in combined.columns:
                combined["published_datetime"] = pd.to_datetime(
                    combined["published_date"], errors="coerce", utc=True
                )
                combined = combined.sort_values(
                    by=["published_datetime", "scraped_date"], ascending=[False, False]
                ).drop(columns=["published_datetime"])

            combined[keep_cols].to_csv(master_path, index=False, encoding="utf-8-sig")

            added = len(new_only)
            now_rows = len(combined)
            feedback = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "file": str(master_path),
                "prev_rows": prev_rows,
                "new_scraped_rows": len(df),
                "added_rows": added,
                "duplicates_skipped": duplicates,
                "final_rows": now_rows,
                "samples_added": new_only[["title", "source", "link"]]
                .head(5)
                .to_dict(orient="records"),
            }

        else:
            # ยังไม่มีไฟล์เดิม → เขียนใหม่ทั้งก้อน
            base = df.copy()
            if "published_date" in base.columns:
                base["published_datetime"] = pd.to_datetime(
                    base["published_date"], errors="coerce", utc=True
                )
                base = base.sort_values(
                    by=["published_datetime", "scraped_date"], ascending=[False, False]
                ).drop(columns=["published_datetime"])
            base[keep_cols].to_csv(master_path, index=False, encoding="utf-8-sig")
            feedback = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "file": str(master_path),
                "prev_rows": 0,
                "new_scraped_rows": len(df),
                "added_rows": len(df),
                "duplicates_skipped": 0,
                "final_rows": len(df),
                "samples_added": base[["title", "source", "link"]]
                .head(5)
                .to_dict(orient="records"),
            }

        # บันทึก feedback JSON
        fb_path = (
            log_dir
            / f"real_news_changes_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        with open(fb_path, "w", encoding="utf-8") as f:
            json.dump(feedback, f, ensure_ascii=False, indent=2)
        self.logger.info(f"บันทึก feedback การอัปเดตแล้ว: {fb_path}")

        # พิมพ์สรุปบนจอ
        print("\n— Update Feedback —")
        print(
            f"เดิม: {feedback['prev_rows']} | ดึงมาใหม่: {feedback['new_scraped_rows']} | เพิ่มจริง: {feedback['added_rows']} | ข้ามซ้ำ: {feedback['duplicates_skipped']} | รวมทั้งหมด: {feedback['final_rows']}"
        )
        return master_path

    def _save_stats(self, data_filename: str):
        stats = {
            **self.stats,
            "scraping_completed_at": datetime.now(timezone.utc).isoformat(),
            "data_file": data_filename,
            "config_used": self.config,
        }
        path = Path(self.output_dir) / f"stats_{Path(data_filename).stem}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        self.logger.info(f"บันทึกสถิติแล้ว: {path}")

    def get_recent_news(self, days_back: int = 7) -> pd.DataFrame:
        cutoff = datetime.now(tz=tz.tzutc()) - timedelta(days=days_back)
        self.logger.info(f"รวบรวมข่าวภาษาไทยย้อนหลัง {days_back} วัน")
        df = self.scrape_all_sources()
        if not df.empty:
            df["published_datetime"] = pd.to_datetime(
                df["published_date"], utc=True, errors="coerce"
            )
            df = df[df["published_datetime"] >= cutoff].drop(
                columns=["published_datetime"]
            )
            self.logger.info(f"กรองเหลือข่าวล่าสุด: {len(df)} บทความ")
        return df

    def print_summary(self):
        print("\n" + "=" * 60)
        print("📊 สรุปการรวบรวมข่าวภาษาไทย")
        print("=" * 60)
        print(f"🔗 RSS Feeds ที่ประมวลผล: {self.stats['total_feeds_processed']}")
        print(f"✅ สำเร็จ: {self.stats['successful_feeds']}")
        print(f"❌ ล้มเหลว: {self.stats['failed_feeds']}")
        print(f"📰 บทความภาษาไทยทั้งหมด (รอบนี้): {self.stats['total_articles_collected']}")
        if self.stats["sources_stats"]:
            print("\n📈 สถิติต่อแหล่งข่าว:")
            for source, count in sorted(
                self.stats["sources_stats"].items(), key=lambda x: x[1], reverse=True
            ):
                print(f"  • {source}: {count} บทความ")
        print("=" * 60)


# ---------- CLI ----------
def main():
    print("🇹🇭 Thai Real News Scraper (Prachachat / Sanook / Thairath)")
    print("กำลังรวบรวมข่าวภาษาไทยจากแหล่งที่เชื่อถือได้...")
    try:
        s = RealNewsScraper()
        print("\n⏳ กำลังดึงข้อมูลจาก RSS feeds ภาษาไทย...")
        df = s.scrape_all_sources()
        if df.empty:
            print("❌ ไม่สามารถดึงข้อมูลได้")
            return
        master = s.save_data(df)  # อัปเดต data/raw/real_news/real_news.csv
        s.print_summary()
        print(f"\n✅ อัปเดตสำเร็จ!\n📁 ไฟล์: {master}\n")
        print("📝 ตัวอย่างข่าว (รอบนี้):")
        for i, row in df.head(3).iterrows():
            title = (
                (row["title"][:60] + "...") if len(row["title"]) > 60 else row["title"]
            )
            print(f"  {i+1}. {title}")
            print(f"     📰 {row['source']} | 📅 {row['published_date'][:10]}\n")
    except KeyboardInterrupt:
        print("\n⏹️ หยุดการทำงานโดยผู้ใช้")
    except Exception as e:
        print(f"❌ เกิดข้อผิดพลาด: {str(e)}")
        logging.error(f"Main execution error: {str(e)}")


if __name__ == "__main__":
    main()
