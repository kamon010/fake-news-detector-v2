# -*- coding: utf-8 -*-
"""
Build Thai news embeddings with WangchanBERTa (mean-pooling or CLS)
- อ่าน CSV รวมข่าว: --input data/datasets/news_dataset.csv
- ฝังเวกเตอร์จากคอลัมน์ข้อความ (ค่าเริ่มต้น content หรือ concat title+content)
- บันทึก:
    data/embeddings/news_embeddings.npy
    data/embeddings/news_meta.parquet
    (ถ้ามี faiss) data/embeddings/news_index.faiss
"""

import os
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModel


# -------- CLI --------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input", required=True, help="CSV รวมข่าว (เช่น data/datasets/news_dataset.csv)"
    )
    p.add_argument(
        "--outdir", default="data/embeddings", help="โฟลเดอร์ปลายทางสำหรับไฟล์เวกเตอร์"
    )
    p.add_argument(
        "--concat_cols",
        nargs="*",
        default=["title", "content"],
        help="คอลัมน์ที่จะ concat เป็นข้อความ (ค่าเริ่มต้น: title content)",
    )
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_len", type=int, default=384)
    p.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    p.add_argument(
        "--save_faiss", action="store_true", help="พยายามสร้าง FAISS index ถ้ามีไลบรารี"
    )
    return p.parse_args()


# -------- Utils --------
def pick_device(pref: str) -> torch.device:
    if pref == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if pref == "cpu":
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def mean_pool(last_hidden, attention_mask):
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden)
    summed = (last_hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-12)
    return summed / counts


def load_model_tokenizer(model_name: str, device: torch.device):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    model = AutoModel.from_pretrained(model_name)
    model.eval().to(device)
    return tokenizer, model


def ensure_outdir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def try_build_faiss(vectors: np.ndarray, out_path: Path):
    try:
        import faiss
    except Exception:
        print("⚠️ ไม่พบ faiss: ข้ามการสร้างดัชนี (ติดตั้งเพิ่มได้ด้วย `pip install faiss-cpu`)")
        return
    dim = vectors.shape[1]
    X = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12)
    index = faiss.IndexFlatIP(dim)
    index.add(X.astype("float32"))
    faiss.write_index(index, str(out_path))
    print(f"✅ Saved FAISS index -> {out_path}")


# -------- Main --------
def main():
    args = parse_args()
    in_path = Path(args.input)
    outdir = Path(args.outdir)
    ensure_outdir(outdir)

    assert in_path.exists(), f"ไม่พบไฟล์อินพุต: {in_path}"
    print(f"📥 Loading dataset: {in_path}")

    try:
        df = pd.read_csv(in_path)
    except UnicodeDecodeError:
        df = pd.read_csv(in_path, encoding="utf-8-sig")

    # รวมข้อความจากหลายคอลัมน์
    for c in args.concat_cols:
        assert c in df.columns, f"ไม่พบคอลัมน์ '{c}' ในไฟล์"
    df["__text__"] = (
        df[args.concat_cols].astype(str).fillna("").agg(" ".join, axis=1).str.strip()
    )
    df = df[df["__text__"].str.len() > 0].reset_index(drop=True)

    # ---- เก็บ metadata ครบทุกคอลัมน์ที่คุณต้องการ ----
    meta_cols = ["title", "content", "published_date", "source", "link", "label"]
    meta_cols = [c for c in meta_cols if c in df.columns]
    safe_meta = df[meta_cols].copy()
    for c in meta_cols:
        safe_meta[c] = safe_meta[c].astype(str).fillna("").str.strip()

    meta_path = outdir / "news_meta.parquet"
    safe_meta.to_parquet(meta_path, index=False)
    print(f"🗂️ Saved metadata -> {meta_path}")

    # เตรียมโมเดล
    MODEL_NAME = "airesearch/wangchanberta-base-att-spm-uncased"
    device = pick_device(args.device)
    print(f"🧠 Loading WangchanBERTa on device: {device.type}")
    tokenizer, model = load_model_tokenizer(MODEL_NAME, device)

    texts = df["__text__"].tolist()
    B = args.batch_size
    L = args.max_len

    all_vecs = []
    for i in tqdm(range(0, len(texts), B), desc="Embedding", unit="batch"):
        batch = texts[i : i + B]
        enc = tokenizer(
            batch, padding=True, truncation=True, max_length=L, return_tensors="pt"
        )
        input_ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attn)
            pooled = mean_pool(out.last_hidden_state, attn)
        all_vecs.append(pooled.cpu())
        if device.type == "mps":
            torch.mps.synchronize()

    emb = torch.cat(all_vecs, dim=0).numpy()
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)

    emb_path = outdir / "news_embeddings.npy"
    np.save(emb_path, emb.astype("float32"))
    print(f"✅ Saved embeddings -> {emb_path}  (shape={emb.shape})")

    if args.save_faiss:
        faiss_path = outdir / "news_index.faiss"
        try_build_faiss(emb, faiss_path)

    print("🎉 Done.")


if __name__ == "__main__":
    main()
