#!/usr/bin/env bash
# macOS/Linux: masaüstü uygulamasını başlat
cd "$(dirname "$0")" && source .venv/bin/activate && python app.py "$@"
