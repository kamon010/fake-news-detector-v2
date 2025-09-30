# src/api/signals.py
from __future__ import annotations


def on_app_start():
    # hook ไว้เผื่ออนาคต (logging/telemetry)
    return {"ok": True}


def on_query_received(q: str):
    # ใส่ log/trace ได้ตามต้องการ
    return {"len": len(q)}
