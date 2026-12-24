#!/usr/bin/env bash
# Double-click in macOS Finder to set up and open Meme Booth Web.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/run.sh" "$@"
