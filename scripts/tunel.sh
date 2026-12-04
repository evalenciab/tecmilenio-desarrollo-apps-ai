#!/usr/bin/env bash
# Publica la API REST local con un tunel rapido de Cloudflare (URL temporal *.trycloudflare.com).
# Requiere: brew install cloudflared      Uso: bash scripts/tunel.sh   (Ctrl+C cierra todo)
set -euo pipefail
cd "$(dirname "$0")/.."
command -v cloudflared >/dev/null || { echo "Instala cloudflared: brew install cloudflared"; exit 1; }
PORT="${PORT:-5001}"
PORT="$PORT" .venv/bin/python -m api.server &
API=$!
trap 'kill $API 2>/dev/null' EXIT
cloudflared tunnel --url "http://127.0.0.1:$PORT"
