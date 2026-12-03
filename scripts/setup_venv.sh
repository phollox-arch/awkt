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

set -euo pipefail

# Setup a local Python virtual environment for AWKT development.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${1:-${REPO_ROOT}/.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    echo "Error: ${PYTHON_BIN} not found. Set PYTHON_BIN=/path/to/python3 and retry." >&2
    exit 1
fi

echo "Creating virtual environment in ${VENV_DIR} using $(${PYTHON_BIN} --version)..."
if ! "${PYTHON_BIN}" -m venv "${VENV_DIR}"; then
    echo "Error: Failed to create virtualenv (ensure python3-venv is installed, e.g. 'sudo apt install python3-venv')." >&2
    rm -rf "${VENV_DIR}"
    exit 1
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip setuptools wheel
python -m pip install -r "${REPO_ROOT}/requirements.txt"
python -m pip install -e "${REPO_ROOT}[dev]"

echo ""
echo "AWKT virtual environment is ready."
echo "Activate it with: source ${VENV_DIR}/bin/activate"
echo "Run tests with:   pytest"
