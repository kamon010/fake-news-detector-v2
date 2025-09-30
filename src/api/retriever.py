# -*- coding: utf-8 -*-
"""
VectorRetriever (WangchanBERTa + FAISS-first)
- ใช้เวกเตอร์ข่าวที่สร้างไว้ (news_embeddings.npy) + meta (news_meta.parquet)
- ถ้ามีไฟล์ FAISS (news_index.faiss) จะใช้เป็นหลัก, ไม่มีก็คำนวณด้วย NumPy
- เข้ารหัส query ด้วย WangchanBERTa (mean-pooling) แล้ว L2-normalize
"""

from __future__ import annotations
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import faiss  # type: ignore
except Exception:
    faiss = None

import torch
from transformers import AutoTokenizer, AutoModel

__all__ = ["VectorRetriever"]


def _pick_device(pref: str = "auto") -> torch.device:
    if pref == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if pref == "cpu":
        return torch.device("cpu")
    # auto
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _mean_pool(last_hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # last_hidden: [B,T,H], mask: [B,T]
    mask = mask.unsqueeze(-1)  # [B,T,1]
    summed = (last_hidden * mask).sum(1)  # [B,H]
    counts = mask.sum(1).clamp(min=1)  # [B,1]
    return summed / counts


class VectorRetriever:
    """
    เวกเตอร์รีทรีฟเวอร์ (WangchanBERTa เท่านั้น)

    ไฟล์ดีฟอลต์:
      meta : data/embeddings/news_meta.parquet
      emb  : data/embeddings/news_embeddings.npy
      faiss: data/embeddings/news_index.faiss (ถ้ามี)
    """

    def __init__(
        self,
        meta_path: str = "data/embeddings/news_meta.parquet",
        emb_path: str = "data/embeddings/news_embeddings.npy",
        index_path: str = "data/embeddings/news_index.faiss",
        *,
        device: str = "auto",
        min_score: Optional[float] = None,
        batch_encode: bool = False,
    ):
        self.meta_path = meta_path
        self.emb_path = emb_path
        self.index_path = index_path
        self.device = _pick_device(device)
        self.min_score = None if min_score is None else float(min_score)
        self.batch_encode = bool(batch_encode)

        # -------- load meta --------
        if not os.path.exists(self.meta_path):
            raise FileNotFoundError(f"meta not found: {self.meta_path}")
        if not os.path.exists(self.emb_path):
            raise FileNotFoundError(f"embeddings not found: {self.emb_path}")

        self.meta = pd.read_parquet(self.meta_path).fillna("")
        # เก็บข้อความเต็มไว้โชว์ได้
        self.corpus = (
            self.meta.get("title").astype(str)
            + " "
            + self.meta.get("content").astype(str)
        ).tolist()

        # -------- load embeddings (and normalize) --------
        emb = np.load(self.emb_path)
        if emb.ndim != 2:
            raise ValueError(f"embeddings shape invalid: {emb.shape}")
        self.emb = emb.astype("float32")
        self.emb /= np.linalg.norm(self.emb, axis=1, keepdims=True) + 1e-12

        # -------- load FAISS (if available) --------
        self.index = None
        self.faiss_ok = False
        if faiss is not None and os.path.exists(self.index_path):
            try:
                self.index = faiss.read_index(self.index_path)
                self.faiss_ok = True
            except Exception:
                self.faiss_ok = False

        # -------- load encoder (WangchanBERTa) --------
        self.model_name = os.getenv(
            "EMBED_MODEL_NAME", "airesearch/wangchanberta-base-att-spm-uncased"
        )
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=False)
        self.model = AutoModel.from_pretrained(self.model_name)
        self.model.eval().to(self.device)
        try:
            torch.set_num_threads(1)
        except Exception:
            pass

    # ---------- encoding ----------
    def _encode(self, texts: List[str], max_len: int = 384) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.emb.shape[1]), dtype="float32")
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        with torch.no_grad():
            input_ids = enc["input_ids"].to(self.device)
            attn = enc["attention_mask"].to(self.device)
            out = self.model(input_ids=input_ids, attention_mask=attn)
            pooled = _mean_pool(out.last_hidden_state, attn)  # [B,H]
            if self.device.type == "mps":
                torch.mps.synchronize()
        x = pooled.cpu().numpy().astype("float32")
        x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
        return x

    # ---------- search core ----------
    def _topk_by_faiss(self, q: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        D, I = self.index.search(q.astype("float32"), k)
        sims = D.ravel().astype("float32")
        return sims, I.ravel().astype(int)

    def _topk_by_numpy(self, q: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        sims = (self.emb @ q.T).ravel()  # cosine (ทุกอย่าง normalized แล้ว)
        idx = np.argsort(-sims)[:k]
        return sims[idx].astype("float32"), idx.astype(int)

    def _format(self, sims: np.ndarray, idxs: np.ndarray) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for rank, (s, i) in enumerate(zip(sims.tolist(), idxs.tolist()), start=1):
            row = self.meta.iloc[int(i)].to_dict()
            out.append(
                {
                    "row_id": int(i),
                    "rank": rank,
                    "score": float(s),
                    "id": (
                        int(row.get("id", i))
                        if str(row.get("id", "")).strip().isdigit()
                        else int(i)
                    ),
                    "title": row.get("title") or "",
                    "url": row.get("url") or row.get("link") or None,
                    "date": (
                        str(row.get("published_date") or row.get("date"))
                        if (row.get("published_date") or row.get("date"))
                        not in ("", None, "nan")
                        else None
                    ),
                    "content": row.get("content") or "",
                    "source": row.get("source") or None,
                    "label": (row.get("label") or "").strip() or None,
                    "content_preview": (row.get("content") or "").replace("\n", " ")[
                        :260
                    ]
                    + ("…" if len(row.get("content") or "") > 260 else ""),
                }
            )
        return out

    # ---------- public API ----------
    def search(
        self, query: str, k: int = 5, *, max_len: int = 384
    ) -> List[Dict[str, Any]]:
        k = int(max(1, min(50, k)))
        q = self._encode([query], max_len=max_len)
        if self.faiss_ok and self.index is not None:
            sims, idxs = self._topk_by_faiss(q, k)
        else:
            sims, idxs = self._topk_by_numpy(q, k)

        if self.min_score is not None:
            mask = sims >= self.min_score
            sims, idxs = sims[mask], idxs[mask]
        return self._format(sims[:k], idxs[:k])

    # ---------- debug ----------
    def debug_status(self) -> Dict[str, Any]:
        status: Dict[str, Any] = {
            "meta_path": self.meta_path,
            "emb_path": self.emb_path,
            "index_path": self.index_path,
            "meta_rows": int(self.meta.shape[0]),
            "embed_model": self.model_name,
            "faiss_ok": bool(self.faiss_ok),
            "device": self.device.type,
        }
        try:
            norms = np.linalg.norm(self.emb, axis=1)
            status.update(
                {
                    "emb_shape": tuple(self.emb.shape),
                    "emb_norm_min": float(np.min(norms)),
                    "emb_norm_max": float(np.max(norms)),
                    "emb_norm_mean": float(np.mean(norms)),
                }
            )
        except Exception:
            status["emb_shape"] = tuple(self.emb.shape)
        if self.faiss_ok and self.index is not None:
            try:
                mt = getattr(self.index, "metric_type", None)
                if mt is not None and hasattr(faiss, "METRIC_INNER_PRODUCT"):
                    status["faiss_metric_type"] = (
                        "IP"
                        if mt == faiss.METRIC_INNER_PRODUCT
                        else ("L2" if mt == faiss.METRIC_L2 else int(mt))
                    )
            except Exception:
                pass
        return status

    def selfcheck_alignment(self, samples: int = 10, k: int = 1) -> Dict[str, Any]:
        rng = np.random.default_rng(1234)
        n = int(max(1, min(100, samples)))
        idxs = rng.choice(self.meta.shape[0], size=n, replace=False).tolist()
        hits, scores, misses = 0, [], []
        for ridx in idxs:
            title = str(self.meta.iloc[ridx].get("title") or "").strip() or " "
            q = self._encode([title])
            sims, I = (
                self._topk_by_faiss(q, k)
                if self.faiss_ok and self.index is not None
                else self._topk_by_numpy(q, k)
            )
            if I.size and int(I[0]) == ridx:
                hits += 1
            else:
                if I.size:
                    top_idx = int(I[0])
                    misses.append(
                        {
                            "query_row": int(ridx),
                            "top_row": int(top_idx),
                            "top_row_title": str(
                                self.meta.iloc[top_idx].get("title") or ""
                            ),
                            "score_top": float(sims[0]),
                        }
                    )
            if sims.size:
                scores.append(float(sims[0]))
        return {
            "samples": n,
            "hit_at_1": hits,
            "hit_rate": (hits / n),
            "avg_top1_score": float(np.mean(scores)) if scores else None,
            "miss_examples": misses[:5],
        }
