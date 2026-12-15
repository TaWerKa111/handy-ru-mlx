#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HANDY_DIR="$HOME/Library/Application Support/com.pais.handy"
HOOKS_DIR="$HANDY_DIR/hooks"
EDITOR_DIR="$HANDY_DIR/LocalEditor"
MODELS_DIR="$HANDY_DIR/models"
LAUNCH_DIR="$HOME/Library/LaunchAgents"
PORT=61966
DEFAULT_MODEL="Qwen3-4B-Instruct-2507-4bit"

SKIP_BREW=0
SKIP_MODELS=0
ALL_MODELS=0
KEEP_SETTINGS=0
NO_START=0

for arg in "$@"; do
  case "$arg" in
    --skip-brew) SKIP_BREW=1 ;;
    --skip-models) SKIP_MODELS=1 ;;
    --all-models) ALL_MODELS=1 ;;
    --keep-settings) KEEP_SETTINGS=1 ;;
    --no-start) NO_START=1 ;;
    -h|--help)
      cat <<'EOF'
Usage: ./install.sh [options]

Options:
  --skip-brew       Do not install Handy / python@3.12 via Homebrew
  --skip-models     Do not download HuggingFace ASR/LLM models
  --all-models      Also download Nemotron-Fast-Live + Qwen2.5-1.5B-Instruct-4bit
  --keep-settings   Keep existing Handy settings_store.json untouched
  --no-start        Do not load the LaunchAgent after installation
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Error: This setup targets macOS (Apple Silicon)." >&2
  exit 1
fi

if [[ "$(uname -m)" != "arm64" ]]; then
  echo "Warning: MLX requires Apple Silicon (arm64). Detected $(uname -m)." >&2
fi

if [[ "$SKIP_BREW" -eq 0 ]] && command -v brew >/dev/null 2>&1; then
  if [[ ! -d "/Applications/Handy.app" ]]; then
    echo "[brew] Installing Handy..."
    brew install --cask handy
  fi
  if ! command -v python3.12 >/dev/null 2>&1; then
    echo "[brew] Installing python@3.12..."
    brew install python@3.12
  fi
fi

PYTHON_BIN=""
for candidate in /opt/homebrew/bin/python3.12 /usr/local/bin/python3.12 "$(command -v python3.12 2>/dev/null || true)" "$(command -v python3 2>/dev/null || true)"; do
  if [[ -n "$candidate" && -x "$candidate" ]]; then
    PYTHON_BIN="$candidate"
    break
  fi
done

if [[ -z "$PYTHON_BIN" ]]; then
  echo "Error: Python 3.12+ not found. Install it via 'brew install python@3.12'." >&2
  exit 1
fi
echo "[python] Using $PYTHON_BIN ($("$PYTHON_BIN" --version))"

mkdir -p "$HOOKS_DIR" "$EDITOR_DIR" "$MODELS_DIR" "$LAUNCH_DIR"

echo "[hooks] Installing transcription hook and RU IT dictionary..."
cp "$ROOT_DIR/hooks/personal.py" "$HOOKS_DIR/personal.py"
cp "$ROOT_DIR/hooks/ru.json" "$HOOKS_DIR/ru.json"
if [[ ! -f "$HOOKS_DIR/personal.json" ]]; then
  cp "$ROOT_DIR/hooks/personal.json" "$HOOKS_DIR/personal.json"
  chmod 600 "$HOOKS_DIR/personal.json"
else
  echo "[hooks] Preserving existing personal.json"
fi

{
  printf '#!%s -IS\n' "$PYTHON_BIN"
  tail -n +2 "$ROOT_DIR/hooks/transcription"
} > "$HOOKS_DIR/transcription"
chmod 755 "$HOOKS_DIR/transcription"

echo "[editor] Installing LocalEditor MLX server..."
for f in editcore.py fastcore.py guard.py prompt_gen.py server.py voice_route.py; do
  cp "$ROOT_DIR/local-editor/$f" "$EDITOR_DIR/$f"
done

if [[ ! -x "$EDITOR_DIR/editor-env/bin/python" ]]; then
  echo "[venv] Creating $EDITOR_DIR/editor-env..."
  "$PYTHON_BIN" -m venv "$EDITOR_DIR/editor-env"
fi
echo "[venv] Installing Python dependencies..."
"$EDITOR_DIR/editor-env/bin/pip" install --upgrade pip >/dev/null
"$EDITOR_DIR/editor-env/bin/pip" install -r "$ROOT_DIR/local-editor/requirements.txt"

LOCAL_JSON="$EDITOR_DIR/local.json"
if [[ -f "$LOCAL_JSON" ]]; then
  TOKEN="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["token"])' "$LOCAL_JSON")"
  echo "[auth] Reusing existing local.json token"
else
  TOKEN="$("$PYTHON_BIN" -c 'import secrets; print(secrets.token_hex(32))')"
  (
    umask 077
    "$PYTHON_BIN" - "$LOCAL_JSON" "$PORT" "$DEFAULT_MODEL" "$TOKEN" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
cfg = {"port": int(sys.argv[2]), "model": sys.argv[3], "token": sys.argv[4]}
path.write_text(json.dumps(cfg) + "\n", encoding="utf-8")
PY
  )
  echo "[auth] Generated new local.json with random Bearer token"
fi

SETTINGS_DST="$HANDY_DIR/settings_store.json"
if [[ "$KEEP_SETTINGS" -eq 0 ]]; then
  if [[ -f "$SETTINGS_DST" ]]; then
    BACKUP="$HANDY_DIR/settings_store.backup-$(date +%Y%m%d-%H%M%S).json"
    cp "$SETTINGS_DST" "$BACKUP"
    echo "[config] Backed up existing settings_store.json -> $(basename "$BACKUP")"
  fi
  (
    umask 077
    "$PYTHON_BIN" - "$ROOT_DIR/config/settings_store.template.json" "$SETTINGS_DST" "$TOKEN" <<'PY'
import pathlib, sys
src, dst, token = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
content = src.read_text(encoding="utf-8").replace("__LOCAL_EDITOR_TOKEN__", token)
dst.write_text(content, encoding="utf-8")
PY
  )
  echo "[config] Wrote settings_store.json"
fi

if [[ "$SKIP_MODELS" -eq 0 ]]; then
  if [[ "$ALL_MODELS" -eq 1 ]]; then
    "$ROOT_DIR/scripts/download-models.sh" --all-models
  else
    "$ROOT_DIR/scripts/download-models.sh"
  fi
else
  echo "[models] Skipped (--skip-models). Run ./scripts/download-models.sh later."
fi

EDITOR_PLIST="$LAUNCH_DIR/local.handy.qwen-editor.plist"
sed "s|__HOME__|$HOME|g" "$ROOT_DIR/launchagents/local.handy.qwen-editor.plist.tmpl" > "$EDITOR_PLIST"
chmod 600 "$EDITOR_PLIST"

if [[ "$NO_START" -eq 0 ]]; then
  UID_NUM="$(id -u)"
  echo "[launchd] Reloading local.handy.qwen-editor..."
  launchctl bootout "gui/$UID_NUM/local.handy.qwen-editor" 2>/dev/null || true
  launchctl bootstrap "gui/$UID_NUM" "$EDITOR_PLIST"

  echo "[check] Waiting for LocalEditor on http://127.0.0.1:$PORT/status..."
  READY=0
  for _ in $(seq 1 30); do
    if curl -fsS -H "Authorization: Bearer $TOKEN" "http://127.0.0.1:$PORT/status" >/dev/null 2>&1; then
      READY=1
      break
    fi
    sleep 1
  done
  if [[ "$READY" -eq 1 ]]; then
    echo "[ok] LocalEditor is running:"
    curl -fsS -H "Authorization: Bearer $TOKEN" "http://127.0.0.1:$PORT/status"
    echo ""
  else
    echo "[warn] LocalEditor did not respond within 30s (model may still be loading)."
  fi
fi

cat <<'EOF'

============================================================
Installation complete!

Final manual step on macOS (TCC privacy permissions):
  1. System Settings -> Privacy & Security -> Microphone -> enable Handy.app
  2. System Settings -> Privacy & Security -> Accessibility -> enable Handy.app
  3. Restart Handy.app.

Default push-to-talk hotkeys (editable in Handy settings):
  - Right Command: fast transcription + RU IT dictionary hook
  - Left Ctrl + Left Option: transcription + local Qwen3-4B MLX cleanup
============================================================
EOF
