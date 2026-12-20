#!/usr/bin/env bash
# Copyright 2026 Felix Salazar
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Safe pull-only updater for admin-managed AWKT deployments (e.g. VPS).
# Pulls the latest fast-forward commit from origin, syncs the editable install
# if pyproject.toml changed, rebuilds skills/awkt/references/, and runs pytest.
#
# Usage:
#   ./scripts/update_awkt.sh                # pull, rebuild skill refs, run pytest
#   ./scripts/update_awkt.sh --skip-tests   # pull and rebuild skill refs only
#   ./scripts/update_awkt.sh --sync-deps    # force pip install -e . even if pyproject unchanged

set -euo pipefail

SKIP_TESTS=0
FORCE_SYNC_DEPS=0

for arg in "$@"; do
    case "$arg" in
        --skip-tests) SKIP_TESTS=1 ;;
        --sync-deps) FORCE_SYNC_DEPS=1 ;;
        -h|--help)
            sed -n '16,23p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -n "$(git status --porcelain)" ]]; then
    echo "ERROR: Working tree is dirty. Refusing to pull over local changes." >&2
    git status -s >&2
    exit 1
fi

OLD_HEAD="$(git rev-parse HEAD)"
echo "[1/4] Pulling latest fast-forward commits from origin..."
git pull --ff-only
NEW_HEAD="$(git rev-parse HEAD)"

PYTHON_BIN="${AWKT_PYTHON:-$REPO_ROOT/.venv/bin/python}"
PIP_BIN="${AWKT_PIP:-$REPO_ROOT/.venv/bin/pip}"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "ERROR: Python interpreter not found at $PYTHON_BIN" >&2
    exit 1
fi

PYPROJECT_CHANGED=0
if [[ "$OLD_HEAD" != "$NEW_HEAD" ]]; then
    if git diff --name-only "$OLD_HEAD" "$NEW_HEAD" | grep -qx "pyproject.toml"; then
        PYPROJECT_CHANGED=1
    fi
fi

if [[ "$FORCE_SYNC_DEPS" -eq 1 || "$PYPROJECT_CHANGED" -eq 1 ]]; then
    echo "[2/4] Syncing editable install via pip..."
    "$PIP_BIN" install -e "$REPO_ROOT"
else
    echo "[2/4] pyproject.toml unchanged; skipping pip install."
fi

echo "[3/4] Rebuilding agent skill API references..."
"$PYTHON_BIN" "$REPO_ROOT/scripts/generate_skill_api.py"

if [[ "$SKIP_TESTS" -eq 0 ]]; then
    echo "[4/4] Running test suite..."
    "$PYTHON_BIN" -m pytest -q
else
    echo "[4/4] Skipping test suite (--skip-tests)."
fi

echo "AWKT updated cleanly: ${OLD_HEAD:0:7} -> ${NEW_HEAD:0:7}"
