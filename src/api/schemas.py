# src/api/schemas.py
# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ===== Request / Query =====
class VerifyRequest(BaseModel):
    query: str = Field(..., description="ข้อความข่าว/claim ภาษาไทยที่ต้องการตรวจสอบ")
    k: int = Field(5, ge=1, le=50, description="จำนวนข่าวใกล้เคียงที่ดึงมา")


# ===== Retrieval =====
class RetrievalItem(BaseModel):
    row_id: int
    rank: int
    score: float
    id: int
    title: str
    url: Optional[str] = None
    date: Optional[str] = None
    content: str
    source: Optional[str] = None
    label: Optional[str] = None
    content_preview: Optional[str] = None


class RetrievalResponse(BaseModel):
    query: str
    # retriever คืน dict ที่อาจมีคีย์ยืดหยุ่น → ใช้ Dict[str, Any] เพื่อไม่บังคับ schema เกินไป
    results: List[Dict[str, Any]]


# ===== NLI summary =====
class NliScores(BaseModel):
    entailment: float = 0.0
    neutral: float = 0.0
    contradiction: float = 0.0


class NLIResult(BaseModel):
    label: str = Field("neutral", description="entailment | neutral | contradiction")
    scores: NliScores


# ===== Per-result compare verdict =====
class CompareVerdict(BaseModel):
    same_topic: bool = Field(
        False, description="True ถ้าเป็นข่าวเดียวกันหรือข่าวขัดแย้ง (same/contradiction)"
    )
    relation: str = Field(
        "uncertain", description="same | unrelated | contradiction | uncertain"
    )
    reasons: List[str] = Field(default_factory=list)
    # ใช้โครง {q: str, a: str} เพื่อแสดงจุดที่ขัดแย้ง/สอดคล้อง
    conflicting_spans: List[Dict[str, str]] = Field(default_factory=list)


class PerResultAnalysis(BaseModel):
    row_id: int
    same_story_badge: CompareVerdict


# ===== Verify (full response) =====
class VerifyResponse(BaseModel):
    query: str
    results: List[Dict[str, Any]]
    per_result: List[PerResultAnalysis]
    nli_summary: NLIResult
    banner: Dict[str, str]
    model: str


__all__ = [
    "VerifyRequest",
    "RetrievalItem",
    "RetrievalResponse",
    "NliScores",
    "NLIResult",
    "CompareVerdict",
    "PerResultAnalysis",
    "VerifyResponse",
]
