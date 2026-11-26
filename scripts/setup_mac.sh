#!/usr/bin/env bash
# Set up PresensiWajah on macOS. Run from the project folder:  bash scripts/setup_mac.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python3.11}"
echo "== PresensiWajah: setup macOS ($(uname -m)) =="
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "Python 3.11 tidak ditemukan. Pasang 'macOS 64-bit universal2 installer' Python 3.11.x dari https://www.python.org/downloads/macos/ lalu jalankan lagi."
  exit 1
fi
"$PY" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 1)' || { echo "Butuh Python 3.11, ditemukan: $("$PY" --version)"; exit 1; }

# python.org builds for macOS ship without root certificates until "Install Certificates.command" is run;
# without them DeepFace cannot download the model weights (CERTIFICATE_VERIFY_FAILED).
if ! "$PY" -c 'import urllib.request; urllib.request.urlopen("https://github.com", timeout=10)' >/dev/null 2>&1; then
  echo "Python belum bisa membuka koneksi HTTPS. Buka Finder > Applications > Python 3.11 > 'Install Certificates.command', lalu jalankan lagi."
  echo "(Atau periksa koneksi internet.)"
  exit 1
fi

[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
if ! .venv/bin/python -m pip install -r requirements.lock.txt; then
  echo
  echo "Pemasangan versi yang dikunci gagal (lihat error di atas). Jangan mengganti versi sendiri;"
  echo "periksa pesan error di atas. Versi yang sama dengan PC Windows menjaga hasil tetap sama."
  exit 1
fi

if [ ! -f .env ]; then
  cp .env.example .env
  echo ".env dibuat dari .env.example. Isi ADMIN_PASSWORD_HASH dan SECRET_KEY (lihat README bagian Instalasi)."
fi

.venv/bin/python -c "import deepface, tensorflow as tf, cv2, fastapi; from importlib.metadata import version as v; print('deepface', v('deepface'), '| tensorflow', tf.__version__, '| opencv', cv2.__version__, '| fastapi', fastapi.__version__)"
.venv/bin/python -m pytest -q -m "not slow"
echo
echo "Selesai. Jalankan server:  .venv/bin/python -m uvicorn app.main:app --port 8000"
echo "Pertama kali, model (~91 MB) diunduh otomatis: lakukan sekali sebelum hari demo, selagi ada internet."
