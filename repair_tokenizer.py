from huggingface_hub import hf_hub_download
from pathlib import Path

repo = "airesearch/wangchanberta-base-att-spm-uncased"
dst = Path("./data/models/wangchanberta")
dst.mkdir(parents=True, exist_ok=True)

needed = [
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
    "pytorch_model.bin",
]

ok, missing = [], []
for fname in needed:
    try:
        # ดาวน์โหลดลงโฟลเดอร์ปลายทางโดยตรง (ไม่ใช้ symlink)
        p = hf_hub_download(
            repo_id=repo,
            filename=fname,
            local_dir=str(dst),
            local_dir_use_symlinks=False,
        )
        ok.append((fname, p))
    except Exception as e:
        missing.append((fname, str(e)))

print("Downloaded:", [f for f, _ in ok])
if missing:
    print("Missing:", missing)
