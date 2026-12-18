#!/bin/bash
# Double-click to start EDRA (macOS). On Linux: ./start_app.command
# The first start sets up a private Python environment in .venv (a few minutes).
cd "$(dirname "$0")" || exit 1

# Supported Python versions: 3.12-3.14 (every package has a ready-made build).
CHECK='import sys; sys.exit(0 if sys.version_info[:2] in ((3,12),(3,13),(3,14)) else 1)'

if [ -x .venv/bin/python ] && ! .venv/bin/python -c "$CHECK" 2>/dev/null; then
  echo "The existing .venv uses an unsupported Python version; rebuilding it."
  rm -rf .venv
fi
if [ ! -x .venv/bin/python ]; then
  echo "Setting up for the first time. This takes a few minutes and happens only once."
  for py in python3.13 python3.12 python3.14 python3; do
    if command -v "$py" >/dev/null && "$py" -c "$CHECK" 2>/dev/null; then
      "$py" -m venv .venv && break
    fi
  done
  if [ ! -x .venv/bin/python ]; then
    echo "No supported Python was found. This app needs Python 3.12, 3.13 or 3.14."
    echo "Install Python 3.13 from https://www.python.org/downloads/ and try again."
    read -r -p "Press Enter to close."; exit 1
  fi
  .venv/bin/python --version
fi

if ! cmp -s requirements.txt .venv/requirements.installed; then
  echo "Installing the required packages..."
  .venv/bin/python -m pip install --upgrade pip
  if ! .venv/bin/python -m pip install --only-binary=:all: -r requirements.txt; then
    read -r -p "Installing the packages failed. Press Enter to close."; exit 1
  fi
  cp requirements.txt .venv/requirements.installed
fi

echo "Starting EDRA. It opens in your web browser; keep this window open while you use it."
.venv/bin/python -m streamlit run app.py
