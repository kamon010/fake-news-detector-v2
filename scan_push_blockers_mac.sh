#!/usr/bin/env bash
set -euo pipefail

echo "=== [A] Files > 2GB (unpushable anywhere, even LFS) ==="
# ไฟล์เกิน ~1.9GB ใน working tree (ไม่รวม .git)
find . -type f -size +1900M -not -path "./.git/*" -print || true

echo
echo "=== [B] Tracked files 100MB–2GB (NOT LFS) ==="
# สร้างลิสต์ไฟล์ที่ LFS track ไว้ (ถ้ามี)
lfslist="$(mktemp)"
if git lfs version >/dev/null 2>&1; then
  git lfs ls-files -n > "$lfslist" 2>/dev/null || true
else
  : > "$lfslist"
fi

# วนอ่านไฟล์ที่ git track อยู่แบบปลอดภัย (รองรับชื่อไฟล์ที่มีช่องว่าง)
git ls-files -z | while IFS= read -r -d '' f; do
  if [ -f "$f" ] && ! grep -qxF "$f" "$lfslist" 2>/dev/null; then
    # macOS: ใช้ /usr/bin/stat -f %z ; (Linux ใช้ -c %s)
    sz=$(/usr/bin/stat -f %z "$f" 2>/dev/null || /usr/bin/stat -c %s "$f" 2>/dev/null || echo 0)
    if [ "$sz" -ge 100000000 ] && [ "$sz" -lt 2000000000 ]; then
      echo "$f"
    fi
  fi
done

echo
echo "=== [C] LFS-tracked files > 2GB (still blocked) ==="
if git lfs version >/dev/null 2>&1; then
  # ดึงบรรทัดที่บอกขนาด (… (1234567890 B))
  git lfs ls-files --size 2>/dev/null | awk -F'[()]' '
    {
      # $1 = path + ชื่อไฟล์, $2 = ขนาดพร้อมหน่วย เช่น "1234567890 B"
      size=$2
      gsub(/ B/,"",size)
      if (size+0 >= 2000000000) print $0
    }'
else
  echo "git-lfs not found (skip)."
fi

echo
echo "=== [D] Untracked files > 100MB (จะโดนบล็อกถ้าเผลอ add) ==="
git ls-files --others --exclude-standard -z | while IFS= read -r -d '' f; do
  if [ -f "$f" ]; then
    sz=$(/usr/bin/stat -f %z "$f" 2>/dev/null || /usr/bin/stat -c %s "$f" 2>/dev/null || echo 0)
    if [ "$sz" -ge 100000000 ]; then
      echo "$f"
    fi
  fi
done

rm -f "$lfslist"
