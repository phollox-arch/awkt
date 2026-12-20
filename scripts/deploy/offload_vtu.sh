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
# Offload heavy VTU/PVD simulation outputs to remote storage via rclone
# (e.g. Oracle Cloud Always Free Object Storage: 20 GB free).
#
# Usage:
#   ./offload_vtu.sh <local_run_dir> <rclone_remote:bucket/prefix> [--prune]

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <local_run_dir> <rclone_remote:bucket/prefix> [--prune]" >&2
    exit 2
fi

LOCAL_DIR="$1"
REMOTE_DEST="$2"
PRUNE=0
if [[ "${3:-}" == "--prune" ]]; then
    PRUNE=1
fi

if ! command -v rclone >/dev/null 2>&1; then
    echo "ERROR: rclone is not installed." >&2
    exit 1
fi

if [[ ! -d "$LOCAL_DIR" ]]; then
    echo "ERROR: Local directory not found: $LOCAL_DIR" >&2
    exit 1
fi

echo "Copying .vtu/.pvd/.msh files from $LOCAL_DIR -> $REMOTE_DEST ..."
rclone copy "$LOCAL_DIR" "$REMOTE_DEST" \
    --include "*.vtu" \
    --include "*.pvd" \
    --include "*.msh" \
    --progress

if [[ "$PRUNE" -eq 1 ]]; then
    echo "Pruning local .vtu/.pvd files in $LOCAL_DIR ..."
    find "$LOCAL_DIR" -type f \( -name "*.vtu" -o -name "*.pvd" \) -delete
fi

echo "Offload complete: $REMOTE_DEST"
