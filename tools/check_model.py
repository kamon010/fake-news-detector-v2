# tools/check_model.py
# -*- coding: utf-8 -*-
"""
โมดูลตรวจสอบความพร้อมของโมเดล WangchanBERTa (หรือโฟลเดอร์โมเดล HuggingFace อื่น ๆ)

ใช้:
  python tools/check_model.py --model-dir ./data/models/wangchanberta
  python tools/check_model.py --model-dir ./data/models/wangchanberta --repair   # ซ่อม/ดาวน์โหลดไฟล์ที่ขาด

ออฟไลน์:
  export TRANSFORMERS_OFFLINE=1
  python tools/check_model.py --model-dir ./data/models/wangchanberta
"""

from __future__ import annotations
import os
import sys
import json
from pathlib import Path
from typing import List, Tuple

OK = "✅"
NG = "❌"
WARN = "⚠️"

REQUIRED_FILES = [
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "special_tokens_map.json",
    "spm.model",
    "pytorch_model.bin",
]

HF_REPO = os.environ.get("HF_REPO", "airesearch/wangchanberta-base-att-spm-uncased")


def human_size(p: Path) -> str:
    try:
        n = p.stat().st_size
    except Exception:
        return "-"
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}"
        n /= 1024


def is_probably_html(p: Path) -> bool:
    try:
        head = p.open("rb").read(256)
        return head.strip().lower().startswith(b"<html")
    except Exception:
        return False


def check_files(model_dir: Path) -> Tuple[List[str], List[str], List[str]]:
    ok, missing, suspicious = [], [], []
    for f in REQUIRED_FILES:
        p = model_dir / f
        if not p.exists():
            missing.append(f)
            continue
        if p.name.endswith(".json"):
            try:
                json.load(p.open("r"))
            except Exception:
                suspicious.append(f)  # ไม่ใช่ JSON ที่อ่านได้ (อาจเป็นไฟล์ปลอม)
                continue
        if p.name.endswith(".model") and p.stat().st_size < 10_000:
            suspicious.append(f)  # spm.model ปกติเป็น MB
            continue
        if p.name.endswith(".bin") and p.stat().st_size < 50_000_000:
            suspicious.append(f)  # ไฟล์ .bin ปกติ ~400MB
            continue
        if is_probably_html(p):
            suspicious.append(f)
            continue
        ok.append(f)
    return ok, missing, suspicious


def print_report(
    model_dir: Path, ok: List[str], missing: List[str], suspicious: List[str]
) -> None:
    print(f"\nตรวจโฟลเดอร์โมเดล: {model_dir}")
    for f in REQUIRED_FILES:
        p = model_dir / f
        flag = OK if f in ok else (WARN if f in suspicious else NG)
        print(f"  {flag} {f:<24}  {human_size(p):>8}")
    ready = len(missing) == 0 and len(suspicious) == 0
    print("\nสรุป:", "พร้อมใช้งาน 🎉" if ready else "ยังไม่พร้อม")
    if missing:
        print(f" - ขาดไฟล์: {', '.join(missing)}")
    if suspicious:
        print(f" - ไฟล์ผิดปกติ/อ่านไม่ได้: {', '.join(suspicious)}")


def repair(model_dir: Path, files: List[str]) -> None:
    from huggingface_hub import hf_hub_download

    print(f"\nเริ่มซ่อม/ดาวน์โหลดจาก Hugging Face repo: {HF_REPO}")
    for f in files:
        try:
            target = model_dir / f
            target.parent.mkdir(parents=True, exist_ok=True)
            print(f"  ↳ ดึง {f} ... ", end="", flush=True)
            hf_hub_download(
                repo_id=HF_REPO,
                filename=f,
                local_dir=str(model_dir),
                local_dir_use_symlinks=False,
            )
            print("สำเร็จ")
        except Exception as e:
            print(f"ล้มเหลว ({e})")


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="โฟลเดอร์โมเดลที่ต้องการตรวจ")
    ap.add_argument("--repair", action="store_true", help="พยายามดาวน์โหลดไฟล์ที่ขาด/เสีย")
    args = ap.parse_args()

    model_dir = Path(args.model_dir).expanduser().resolve()
    if not model_dir.exists():
        print(f"{NG} ไม่พบโฟลเดอร์: {model_dir}")
        sys.exit(1)

    ok, missing, suspicious = check_files(model_dir)
    print_report(model_dir, ok, missing, suspicious)

    if args.repair:
        offline = os.environ.get("TRANSFORMERS_OFFLINE", "0") == "1"
        if offline:
            print(
                f"\n{NG} โหมดออฟไลน์เปิดอยู่ (TRANSFORMERS_OFFLINE=1) — ไม่สามารถดาวน์โหลดได้"
            )
            sys.exit(2)
        need = sorted(set(missing + suspicious))
        if not need:
            print("\nไม่มีอะไรให้ซ่อม — ไฟล์ครบและปกติ")
        else:
            # ติดตั้ง dep ที่จำเป็น ถ้ายังไม่มี
            try:
                import huggingface_hub  # noqa
            except Exception:
                print("\nติดตั้ง huggingface_hub ...")
                os.system(f"{sys.executable} -m pip install -U huggingface_hub")
            repair(model_dir, need)
            # รายงานซ้ำ
            ok2, missing2, suspicious2 = check_files(model_dir)
            print("\nผลหลังซ่อม:")
            print_report(model_dir, ok2, missing2, suspicious2)
            if len(missing2) == 0 and len(suspicious2) == 0:
                print("\nพร้อมใช้งานแล้ว ✅")
            else:
                print("\nยังพบปัญหา โปรดตรวจสอบสิทธิ์/เครือข่าย หรือดึงไฟล์ด้วยมือ")


if __name__ == "__main__":
    main()
