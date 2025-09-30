# src/datasets/prepare_dataset.py
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]  # root project

fake_news_path = BASE_DIR / "data/raw/fake_news/fake_news.csv"
real_news_path = BASE_DIR / "data/raw/real_news/real_news.csv"
output_path    = BASE_DIR / "data/datasets/news_dataset.csv"


def _read_csv(path: Path) -> pd.DataFrame:
    # รองรับกรณี encoding ต่างกัน
    for enc in (None, "utf-8-sig", "utf-8"):
        try:
            return pd.read_csv(path, encoding=enc) if enc else pd.read_csv(path)
        except UnicodeDecodeError:
            continue
    # ถ้ายังไม่ได้ ให้ลอง engine python
    return pd.read_csv(path, engine="python")


def _pick_first_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """คืนชื่อคอลัมน์แรกที่พบ (case-insensitive) จาก candidates"""
    cols_lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c in df.columns:
            return c
        if c.lower() in cols_lower:
            return cols_lower[c.lower()]
    return None


def _clean_text_series(s: pd.Series) -> pd.Series:
    """แปลงเป็น str, fillna, strip และแทน \n ด้วย space"""
    return (
        s.astype(str)
        .fillna("")
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def _normalize_date_series(s: pd.Series) -> pd.Series:
    """พยายาม parse เป็นวันที่ ISO8601 (ปล่อยสตริงเดิมไว้ถ้า parse ไม่ได้)"""
    parsed = pd.to_datetime(s, errors="coerce", utc=True)
    out = []
    for raw, dt in zip(s.astype(str), parsed):
        if pd.isna(dt):
            out.append(raw.strip())
        else:
            out.append(dt.strftime("%Y-%m-%d"))
    return pd.Series(out, index=s.index)


def load_and_clean(path: Path, label: str, use_source_from_file: bool) -> pd.DataFrame:
    """
    use_source_from_file:
      - True  -> (real_news) ใช้คอลัมน์ source จากไฟล์จริง ๆ (ถ้ามี)
      - False -> (fake_news) ถ้ามี source ใช้, ถ้าไม่มีก็ให้ค่าว่าง
    """
    df = _read_csv(path)

    # แมปคอลัมน์หลัก
    title_col   = _pick_first_col(df, ["title", "headline"])
    content_col = _pick_first_col(df, ["content", "body", "text", "article", "full_text"])
    date_col    = _pick_first_col(df, ["published_date", "date", "published", "pub_date"])
    source_col  = _pick_first_col(df, ["source", "source_name", "publisher", "origin", "site", "domain"])
    link_col    = _pick_first_col(df, ["link", "url", "source_url", "article_url"])

    # เตรียม DataFrame ปลายทาง
    out = pd.DataFrame()
    out["title"]          = _clean_text_series(df[title_col])   if title_col   else ""
    out["content"]        = _clean_text_series(df[content_col]) if content_col else ""
    out["published_date"] = _clean_text_series(df[date_col])    if date_col    else ""
    out["link"]           = _clean_text_series(df[link_col])    if link_col    else ""

    # source rules
    if use_source_from_file and source_col:
        out["source"] = _clean_text_series(df[source_col])
    else:
        out["source"] = _clean_text_series(df[source_col]) if source_col else ""

    # ถ้า content ว่างแต่มี title ให้ fallback ใช้ title เป็น content
    content_empty = out["content"].str.len() == 0
    out.loc[content_empty, "content"] = out.loc[content_empty, "title"]

    # ทำความสะอาดซ้ำอีกรอบเผื่อมี space เกิน
    out["title"]   = _clean_text_series(out["title"])
    out["content"] = _clean_text_series(out["content"])

    # normalize วันที่ (แปลงได้เป็น YYYY-MM-DD, ถ้าไม่ได้คง string เดิม)
    if out["published_date"].notna().any():
        out["published_date"] = _normalize_date_series(out["published_date"])
    else:
        out["published_date"] = ""

    # ใส่ label ให้ชัด (real/fake)
    out["label"] = "real" if label.lower() == "real" else "fake"

    # คอลัมน์เรียงตามมาตรฐาน
    return out[["title", "content", "published_date", "source", "link", "label"]]


def main():
    # fake_news: ถ้ามี source ใช้; ถ้าไม่มี ให้เว้นว่าง
    fake_df = load_and_clean(fake_news_path, label="fake", use_source_from_file=False)
    # real_news: ใช้ source จากไฟล์ real_news.csv
    real_df = load_and_clean(real_news_path, label="real", use_source_from_file=True)

    # รวม
    dataset = pd.concat([fake_df, real_df], ignore_index=True)

    # ตัดแถวที่ title และ content ว่างทั้งคู่
    dataset = dataset[~((dataset["title"] == "") & (dataset["content"] == ""))].copy()

    # ลบข่าวซ้ำ (ใช้ทั้ง title + content)
    dataset = dataset.drop_duplicates(subset=["title", "content"])

    # บันทึก
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"✅ Dataset saved to {output_path}")
    print(f"จำนวนข้อมูลทั้งหมด: {len(dataset)}")
    print(f"ตัวอย่างคอลัมน์ที่ได้: {list(dataset.columns)}")


if __name__ == "__main__":
    main()
