# src/api/diff_highlight.py
from __future__ import annotations
from typing import List, Dict
import difflib


def diff_spans(a: str, b: str, window: int = 32) -> List[Dict[str, str]]:
    """
    หา span ที่ต่างกันระหว่าง a (query) กับ b (article) แบบง่าย ๆ
    คืน [{"q":"...", "a":"..."}] เพื่อใช้เป็น conflicts ได้
    """
    sm = difflib.SequenceMatcher(a=a, b=b)
    out: List[Dict[str, str]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        qa = a[max(0, i1 - window) : min(len(a), i2 + window)]
        qb = b[max(0, j1 - window) : min(len(b), j2 + window)]
        if qa.strip() or qb.strip():
            out.append({"q": qa.strip(), "a": qb.strip()})
        if len(out) >= 6:
            break
    return out
