#!/usr/bin/env bash
# Phantom Voices launcher for macOS / Linux
set -e
cd "$(dirname "$0")"

export COQUI_TOS_AGREED=1          # accepts the Coqui XTTS (CPML) license non-interactively - see README
export PYTHONUNBUFFERED=1
PORT="${PORT:-7860}"; export PORT

# --- ffmpeg check -----------------------------------------------------------
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  echo "ERROR: ffmpeg (and ffprobe) not found. It is required to read recordings, videos and YouTube audio."
  echo "  macOS:          brew install ffmpeg"
  echo "  Ubuntu/Debian:  sudo apt install ffmpeg"
  echo "  Fedora:         sudo dnf install ffmpeg"
  echo "Install it, then run ./run.sh again."
  exit 1
fi

# --- find a suitable Python (3.10 - 3.14) -------------------------------------
PY=""
for c in python3.12 python3.11 python3.13 python3.10 python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,14) else 1)' 2>/dev/null; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
  echo "ERROR: Python 3.10-3.14 is required but was not found. Install it from https://www.python.org/downloads/ and retry."
  exit 1
fi

# --- virtual environment ------------------------------------------------------
if [ ! -x venv/bin/python ]; then
  echo "Creating virtual environment with $($PY --version)..."
  "$PY" -m venv venv
fi
VPY=venv/bin/python
STAMP="venv/.installed-$(cksum < requirements.txt | cut -d' ' -f1)"
if [ ! -f "$STAMP" ]; then
  echo "Installing dependencies (first run takes a few minutes)..."
  "$VPY" -m pip install --upgrade pip
  if [ -n "$TORCH_INDEX" ]; then TI="$TORCH_INDEX"
  elif [ "$(uname -s)" = "Linux" ] && ! command -v nvidia-smi >/dev/null 2>&1; then TI="https://download.pytorch.org/whl/cpu"   # small CPU-only build
  else TI=""; fi
  if [ -n "$TI" ]; then "$VPY" -m pip install torch torchaudio --index-url "$TI"; else "$VPY" -m pip install torch torchaudio; fi
  "$VPY" -m pip install -r requirements.txt
  rm -f venv/.installed-*; touch "$STAMP"
fi

# --- Linux: offer to create a virtual microphone for the live voice changer (Discord) ---
if [ "$(uname -s)" = "Linux" ] && command -v pactl >/dev/null 2>&1 && [ -t 0 ] && [ ! -f venv/.vmic-asked ]; then
  if ! pactl list short sinks 2>/dev/null | grep -q voice_clone_mic; then
    echo
    echo "Optional: create a virtual microphone ('Voice_Clone_Mic') so Discord can hear the live voice changer?"
    read -r -p "Create it now (undone by logging out / pactl unload-module)? [y/N] " ans
    if [ "$ans" = "y" ] || [ "$ans" = "Y" ]; then
      pactl load-module module-null-sink sink_name=voice_clone_mic sink_properties=device.description=Voice_Clone_Mic \
        && pactl load-module module-remap-source master=voice_clone_mic.monitor source_name=voice_clone_mic_src source_properties=device.description=Voice_Clone_Mic_Input \
        && echo "Created. In Discord choose 'Voice_Clone_Mic_Input' (or 'Monitor of Voice_Clone_Mic') as your microphone." \
        || echo "Could not create it. Command: pactl load-module module-null-sink sink_name=voice_clone_mic sink_properties=device.description=Voice_Clone_Mic"
    fi
  fi
  touch venv/.vmic-asked
fi

# Desktop window (pywebview). Optional on Linux (needs GTK or Qt); required-ish on macOS.
if ! "$VPY" -c "import webview" >/dev/null 2>&1; then
  echo "Installing pywebview for the desktop window (optional if it fails)..."
  "$VPY" -m pip install "pywebview>=5" || echo "pywebview not installed; the app will fall back to your browser."
fi

echo
echo "Starting Phantom Voices in its own window..."
echo "First run downloads the XTTS-v2 model (~1.9 GB) - the window shows progress."
echo "Close the window (or Ctrl+C) to stop. Use --browser to force the default browser:"
echo "  $VPY launcher.py --browser"
exec "$VPY" launcher.py
