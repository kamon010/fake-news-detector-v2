# ==== Paths ====
PYTHON := python
PIP := pip

# อ่านค่า .env ถ้ามี
ifneq (,$(wildcard .env))
  include .env
  export
endif

# ==== Tasks ====

.PHONY: help
help:
	@echo "make install        - ติดตั้ง dependencies จาก requirements.txt"
	@echo "make embeddings     - สร้าง embeddings + faiss (ถ้ายังไม่มี)"
	@echo "make run            - รันเซิร์ฟเวอร์ผ่าน run_server.sh"
	@echo "make dev            - รัน uvicorn แบบ reload"
	@echo "make status         - เรียก /api/status"
	@echo "make verify         - ยิง /api/verify ตัวอย่าง"

.PHONY: install
install:
	$(PIP) install -U pip
	$(PIP) install -r requirements.txt

# ระวังให้เซ็ต --input ให้ตรงกับไฟล์รวม (ถ้ามี)
.PHONY: embeddings
embeddings:
	$(PYTHON) src/embeddings/build_embeddings.py \
		--input data/datasets/news_dataset.csv \
		--outdir data/embeddings \
		--text_col content \
		$(if $(filter $(DEVICE),mps),--device mps,--device cpu) \
		--save_faiss || true

.PHONY: run
run:
	./run_server.sh

.PHONY: dev
dev:
	EMB_PATH?=data/embeddings/news_embeddings.npy
	META_PATH?=data/embeddings/news_meta.parquet
	USE_FAISS?=0
	HOST?=127.0.0.1
	PORT?=8000
	DEVICE?=cpu
	UVICORN_WORKERS?=1
	UVICORN_LOG_LEVEL?=debug
	EMB_PATH=$$EMB_PATH META_PATH=$$META_PATH USE_FAISS=$$USE_FAISS \
	MODEL=$$MODEL DEVICE=$$DEVICE \
	uvicorn src.api.server:app --reload --host $$HOST --port $$PORT --log-level $$UVICORN_LOG_LEVEL

.PHONY: status
status:
	curl -s "http://$${HOST:-127.0.0.1}:$${PORT:-8000}/api/status" | $(PYTHON) -m json.tool

.PHONY: verify
verify:
	curl -s "http://$${HOST:-127.0.0.1}:$${PORT:-8000}/api/verify" \
	  -H "Content-Type: application/json" \
	  -d '{"text":"ข่าวลือแจกเงินสดจากรัฐบาล แค่กดลิงก์ลงทะเบียน","k":8}' | $(PYTHON) -m json.tool
