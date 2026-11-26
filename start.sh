#!/usr/bin/env bash
# crousty-auto-router starter.
#   ./start.sh          -> serve the gateway on http://127.0.0.1:8813
#   ./start.sh <args>   -> passthrough: --port 9000, --help, ...
set -euo pipefail
cd "$(dirname "$0")"

# Optional overrides live in .env next to this script (git-ignored): see .env.example.
[ -f .env ] && set -a && . ./.env && set +a

if [ ! -x .venv/bin/crousty ]; then
  echo "First run: creating venv and installing the gateway..."
  python3 -m venv .venv
  .venv/bin/pip install -q -e .
fi

# The gateway itself prints the copyable URL (normalized); CROUSTY_HOST/PORT apply via .env.
exec .venv/bin/crousty "$@"
