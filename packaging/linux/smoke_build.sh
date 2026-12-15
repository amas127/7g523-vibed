#!/usr/bin/env bash
# Local Linux smoke test for the desktop launcher, placeholder bundle,
# and optional PyInstaller build (when pyinstaller is installed).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
    PYTHON="python3"
fi

TMP_DATA="$(mktemp -d "${TMPDIR:-/tmp}/7g523-desktop-smoke.XXXXXX")"
trap 'rm -rf "$TMP_DATA"' EXIT

echo "[smoke] Testing 7g523.desktop --smoke-test against packaging/bundle ..."
"$PYTHON" -m seven523.desktop \
    --bundle-dir "$REPO_ROOT/packaging/bundle" \
    --data-dir "$TMP_DATA" \
    --smoke-test

if "$PYTHON" -c "import PyInstaller" 2>/dev/null; then
    echo "[smoke] PyInstaller detected: building Linux dist/7g523 ..."
    "$PYTHON" -m PyInstaller --clean --noconfirm "$REPO_ROOT/packaging/7g523.spec"
    "$REPO_ROOT/dist/7g523/7g523" --data-dir "$TMP_DATA" --smoke-test
    echo "[smoke] Frozen Linux binary verified: dist/7g523/7g523"
else
    echo "[smoke] PyInstaller not installed in this venv; skipped frozen binary build."
    echo "[smoke] To test frozen Linux builds: uv sync --group packaging && bash packaging/linux/smoke_build.sh"
fi
