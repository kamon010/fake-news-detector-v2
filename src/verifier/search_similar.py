import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel

MODEL_NAME = "airesearch/wangchanberta-base-att-spm-uncased"


def load_meta(meta_path: Path) -> pd.DataFrame:
    if not meta_path.exists():
        sys.exit(f"[ERR] meta not found: {meta_path}")
    try:
        return pd.read_parquet(meta_path)
    except Exception:
        # สำรอง: รองรับ csv เผื่อบางเครื่องไม่มี pyarrow
        return pd.read_csv(meta_path)


def mean_pool(
    last_hidden_state: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    masked = last_hidden_state * mask
    summed = masked.sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def encode_query(text: str, device: str = "cpu", max_len: int = 256) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.eval()
    if device == "mps" and torch.backends.mps.is_available():
        device_t = torch.device("mps")
    elif device == "cuda" and torch.cuda.is_available():
        device_t = torch.device("cuda")
    else:
        device_t = torch.device("cpu")
    model.to(device_t)

    with torch.no_grad():
        toks = tokenizer(
            text, padding=True, truncation=True, max_length=max_len, return_tensors="pt"
        )
        toks = {k: v.to(device_t) for k, v in toks.items()}
        out = model(**toks)
        emb = mean_pool(out.last_hidden_state, toks["attention_mask"])
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
    return emb.cpu().numpy().astype("float32")[0]


def cosine_topk(query_vec: np.ndarray, doc_mat: np.ndarray, k: int):
    # ทั้ง query และ doc_mat ควร normalized อยู่แล้ว; ถ้าไม่มั่นใจ normalize อีกครั้ง
    q = query_vec / (np.linalg.norm(query_vec) + 1e-12)
    D = doc_mat / (np.linalg.norm(doc_mat, axis=1, keepdims=True) + 1e-12)
    sims = D @ q
    if k >= len(sims):
        idx = np.argsort(-sims)
    else:
        # ใช้ argpartition เร็วขึ้น
        part = np.argpartition(-sims, k)[:k]
        idx = part[np.argsort(-sims[part])]
    return idx, sims[idx]


def search_numpy(query: str, emb_path: Path, meta_path: Path, k: int, device: str):
    if not emb_path.exists():
        sys.exit(f"[ERR] embeddings not found: {emb_path}")
    meta = load_meta(meta_path)
    emb = np.load(emb_path)
    if len(meta) != emb.shape[0]:
        sys.exit(f"[ERR] meta rows ({len(meta)}) != embeddings rows ({emb.shape[0]})")

    qv = encode_query(query, device=device)
    idx, scores = cosine_topk(qv, emb, k)

    return meta.iloc[idx].reset_index(drop=True), scores


def search_faiss(query: str, index_path: Path, meta_path: Path, k: int, device: str):
    try:
        import faiss  # import ภายในเพื่อกันล่มเครื่องที่ไม่มี FAISS
    except Exception as e:
        sys.exit(f"[ERR] Cannot import faiss: {e}\n=> Use NumPy mode instead.")

    if not index_path.exists():
        sys.exit(f"[ERR] index not found: {index_path}")
    meta = load_meta(meta_path)

    index = faiss.read_index(str(index_path))
    qv = encode_query(query, device=device).reshape(1, -1).astype("float32")
    # FAISS ใช้ L2/inner product ตามชนิด index; เราสร้างจากเวกเตอร์ normalized แล้ว
    sims, ids = index.search(qv, min(k, len(meta)))
    ids = ids[0]
    sims = sims[0]
    # กรอง id ที่เป็น -1 (เผื่อกรณี k > n)
    mask = ids >= 0
    ids = ids[mask]
    sims = sims[mask]
    return meta.iloc[ids].reset_index(drop=True), sims


def clip(s: str, n=200):
    if not isinstance(s, str):
        return ""
    s = s.strip().replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", required=True, help="ข้อความ/พาดหัว ที่ต้องการตรวจสอบ")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")

    # โหมด NumPy (แนะนำ)
    ap.add_argument(
        "--emb",
        type=str,
        default="data/embeddings/news_embeddings.npy",
        help="พาธไฟล์ embeddings (.npy) เมื่อใช้โหมด NumPy",
    )
    # โหมด FAISS (ทางเลือก)
    ap.add_argument(
        "--index", type=str, default=None, help="พาธไฟล์ FAISS index (.faiss)"
    )

    ap.add_argument(
        "--meta",
        type=str,
        default="data/embeddings/news_meta.parquet",
        help="พาธเมทาดาต้า (.parquet หรือ .csv)",
    )

    args = ap.parse_args()
    meta_path = Path(args.meta)

    # เลือกโหมด: ถ้ามี --index ให้ใช้ FAISS, ถ้าไม่มีก็ใช้ NumPy
    if args.index:
        index_path = Path(args.index)
        hits, scores = search_faiss(
            args.query, index_path, meta_path, args.k, args.device
        )
        mode = "FAISS"
    else:
        emb_path = Path(args.emb)
        hits, scores = search_numpy(
            args.query, emb_path, meta_path, args.k, args.device
        )
        mode = "NumPy"

    print(f"\n🔎 Mode: {mode} | k={len(hits)}")
    print(f"📝 Query: {args.query}\n")
    for i, (row_idx) in enumerate(hits.index, start=1):
        row = hits.loc[row_idx]
        title = row.get("title", "")
        source = row.get("source", "")
        pdate = row.get("published_date", "")
        link = row.get("link", "")
        content = row.get("content", "")
        score = float(scores[i - 1])
        print(f"[{i}] score={score:.4f}")
        print(f"    • {title}")
        if source or pdate:
            print(f"      {source} | {pdate}")
        if link:
            print(f"      {link}")
        if content:
            print(f"      {clip(content, 220)}")
        print()
    print("✅ done.")


if __name__ == "__main__":
    main()

