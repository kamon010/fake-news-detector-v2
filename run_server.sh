#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export PYTHONPATH="$(pwd)"
export LOGLEVEL=${LOGLEVEL:-INFO}

uvicorn src.api.server:app --reload --host 127.0.0.1 --port 8010
