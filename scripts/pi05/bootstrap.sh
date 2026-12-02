#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p external .tmp
export TMPDIR="$PWD/.tmp"
pin=d711565315886bb571dfcb12a1288a99cfee1857
if ! test -d external/openpi/.git; then
  git clone --branch jzc-dev https://github.com/xucj98/openpi.git external/openpi
  git -C external/openpi checkout --detach "$pin"
fi
test "$(git -C external/openpi rev-parse HEAD)" = "$pin"
git -C external/openpi diff --exit-code
git -C external/openpi diff --cached --exit-code
# Use the administrator-configured uv/HF caches unchanged.
UV_PROJECT_ENVIRONMENT="$PWD/.pi05-venv" "${PI05_UV_BIN:-uv}" sync --project external/openpi --frozen --no-dev --python 3.11
"${PI05_UV_BIN:-uv}" pip install --python .pi05-venv/bin/python pytest==8.3.5
"${PI05_UV_BIN:-uv}" pip check --python .pi05-venv/bin/python
