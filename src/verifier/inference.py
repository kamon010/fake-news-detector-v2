# src/verifier/inference.py
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel

try:
    import faiss  # optional

    _HAS_FAISS = True
except Exception:
    _HAS_FAISS = False


def load_tokenizer(model_name: str):
    # ใช้ slow tokenizer เสมอ เพื่อลด segfault
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    return tok


@torch.no_grad()
def encode_texts(model, tokenizer, texts, device="cpu", max_len=256):
    enc = tokenizer(
        texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt"
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    out = model(**enc).last_hidden_state  # [B, L, H]
    attn = enc["attention_mask"].unsqueeze(-1)  # [B, L, 1]
    # mean-pooling ด้วย mask
    summed = (out * attn).sum(dim=1)  # [B, H]
    counts = attn.sum(dim=1).clamp(min=1)  # [B, 1]
    vecs = (summed / counts).cpu().numpy()  # [B, H]
    # ทำ L2 normalize เพื่อใช้ cosine similarity / IP
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
    return vecs / norms


def topk_numpy(query_vec, emb, k=8):
    # cosine sim = dot(q, X) เมื่อทุกเวคเตอร์ normalized แล้ว
    sims = emb @ query_vec.reshape(-1, 1)  # [N,1]
    sims = sims.ravel()
    idx = np.argpartition(-sims, kth=min(k, len(sims) - 1))[:k]
    idx = idx[np.argsort(-sims[idx])]
    return idx, sims[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", required=True, type=str)
    ap.add_argument("--meta", required=True, type=str)
    ap.add_argument("--emb", required=True, type=str)
    ap.add_argument("--index", type=str, default=None)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    ap.add_argument(
        "--model", type=str, default="airesearch/wangchanberta-base-att-spm-uncased"
    )
    ap.add_argument(
        "--engine",
        choices=["faiss", "numpy"],
        default="faiss",
        help="เลือก backend สำหรับค้นหาใกล้เคียง (faiss เร็วกว่า, numpy เสถียรกว่า)",
    )
    args = ap.parse_args()

    print(f"📥 Loading meta: {args.meta}")
    meta = (
        pd.read_parquet(args.meta)
        if args.meta.endswith(".parquet")
        else pd.read_csv(args.meta)
    )

    print(f"📥 Loading embeddings: {args.emb}")
    emb = np.load(args.emb)
    # ensure normalized
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)

    use_device = args.device
    if use_device == "mps" and not torch.backends.mps.is_available():
        print("⚠️ MPS ไม่พร้อมใช้งาน เปลี่ยนไปใช้ CPU")
        use_device = "cpu"
    if use_device == "cuda" and not torch.cuda.is_available():
        print("⚠️ CUDA ไม่พร้อมใช้งาน เปลี่ยนไปใช้ CPU")
        use_device = "cpu"

    print(f"🧠 Loading model: {args.model} on {use_device}")
    tokenizer = load_tokenizer(args.model)
    model = AutoModel.from_pretrained(args.model)
    model.eval().to(use_device)

    # encode query
    q_vec = encode_texts(model, tokenizer, [args.query], device=use_device)[0]

    # choose engine
    engine = args.engine
    index = None
    if engine == "faiss":
        if not _HAS_FAISS:
            print("⚠️ ไม่มี faiss ในสภาพแวดล้อม → ใช้ numpy แทน")
            engine = "numpy"
        elif not args.index:
            print("⚠️ ไม่ได้ระบุ --index → ใช้ numpy แทน")
            engine = "numpy"
        else:
            try:
                print(f"📥 Loading FAISS index: {args.index}")
                index = faiss.read_index(args.index)
            except Exception as e:
                print(f"⚠️ เปิด FAISS index ไม่ได้ ({e}) → ใช้ numpy แทน")
                engine = "numpy"

    print(f"\n🔎 Engine: {engine} | k={args.k}")
    print(f"📝 Query: {args.query}\n")

    if engine == "faiss":
        # FAISS ใช้ inner product; เรา normalize แล้ว ดังนั้น ~ cosine sim
        qv = q_vec.astype(np.float32)
        qv = qv.reshape(1, -1)
        D, I = index.search(qv, args.k)
        scores = D[0]
        idxs = I[0]
    else:
        idxs, scores = topk_numpy(q_vec, emb, k=args.k)

    # แสดงผล
    for rank, (i, sc) in enumerate(zip(idxs, scores), 1):
        row = meta.iloc[int(i)]
        title = str(row.get("title", "") or "")
        src = str(row.get("source", "") or "")
        pub = str(row.get("published_date", "") or "")
        link = str(row.get("link", "") or "")
        print(f"[{rank}] score={sc:.4f}")
        print(f"    • {title}")
        if src or pub:
            print(f"       | {src} | {pub}")
        if link:
            print(f"       ↪ {link}")
        print()

    print("✅ done.")


if __name__ == "__main__":
    main()
