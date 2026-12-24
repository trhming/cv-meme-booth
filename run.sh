#!/usr/bin/env bash
# One-click launcher for Linux and macOS
# Options:
#   ./run.sh              -> Open Web Booth in the browser (default)
#   ./run.sh --app        -> Open a frameless Chrome/Edge window
#   ./run.sh --desktop    -> Open the OpenCV desktop window
#   ./run.sh --setup-only -> Install dependencies, download models and verify images
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

# Default to --web unless a UI mode or --setup-only was specified.
HAS_UI_FLAG=0
for arg in "$@"; do
    case "$arg" in
        --web|--app|--desktop|--setup-only)
            HAS_UI_FLAG=1
            ;;
    esac
done
if [ "$HAS_UI_FLAG" -eq 0 ]; then
    set -- --web "$@"
fi

if [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
    exec "$SCRIPT_DIR/.venv/bin/python" "$SCRIPT_DIR/run.py" "$@"
elif command -v python3 >/dev/null 2>&1; then
    exec python3 "$SCRIPT_DIR/run.py" "$@"
elif command -v python >/dev/null 2>&1; then
    exec python "$SCRIPT_DIR/run.py" "$@"
elif command -v uv >/dev/null 2>&1; then
    uv sync --python 3.12
    exec "$SCRIPT_DIR/.venv/bin/python" "$SCRIPT_DIR/run.py" "$@"
else
    echo "[setup] Python and uv were not found. Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    uv sync --python 3.12
    exec "$SCRIPT_DIR/.venv/bin/python" "$SCRIPT_DIR/run.py" "$@"
fi
