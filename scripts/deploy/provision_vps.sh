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
# Provision an Ubuntu/Debian VPS (including Oracle Cloud Always Free ARM64)
# for dual-role AWKT + Gemini CLI + Telegram operation:
#   - Linux user `awkt-admin`: owns /opt/awkt & .venv (pull-only updates)
#   - Linux user `awkt-user`:  read-only access to /opt/awkt & .venv (no pip/git)
#
# Run as root (sudo ./provision_vps.sh):
#   REPO_URL=https://github.com/phollox-arch/awkt.git sudo -E ./provision_vps.sh

set -euo pipefail

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
    echo "ERROR: Please run as root (e.g. sudo -E $0)." >&2
    exit 1
fi

REPO_URL="${REPO_URL:-https://github.com/phollox-arch/awkt.git}"
INSTALL_DIR="${INSTALL_DIR:-/opt/awkt}"
ADMIN_USER="${ADMIN_USER:-awkt-admin}"
RUNNER_USER="${RUNNER_USER:-awkt-user}"
INSTALL_RCLONE="${INSTALL_RCLONE:-1}"

echo "=== [1/6] Installing base OS packages (Python, git, curl, build tools) ==="
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq \
    git curl ca-certificates gnupg sudo \
    python3 python3-venv python3-dev build-essential \
    libglu1-mesa libxrender1 libxcursor1 libxft2 libxinerama1
if [[ "$INSTALL_RCLONE" -eq 1 ]]; then
    apt-get install -y -qq rclone
fi

echo "=== [2/6] Installing Node.js 22 LTS and @google/gemini-cli ==="
if ! command -v node >/dev/null 2>&1; then
    curl -fsSL https://deb.nodesource.com/setup_22.x | bash -
    apt-get install -y -qq nodejs
fi
if ! command -v gemini >/dev/null 2>&1; then
    npm install -g @google/gemini-cli
fi

echo "=== [3/6] Creating Linux users ($ADMIN_USER, $RUNNER_USER) ==="
id -u "$ADMIN_USER" >/dev/null 2>&1 || useradd -m -s /bin/bash "$ADMIN_USER"
id -u "$RUNNER_USER" >/dev/null 2>&1 || useradd -m -s /bin/bash "$RUNNER_USER"

mkdir -p "/home/$ADMIN_USER/runs" "/home/$RUNNER_USER/runs"
chown -R "$ADMIN_USER:$ADMIN_USER" "/home/$ADMIN_USER/runs"
chown -R "$RUNNER_USER:$RUNNER_USER" "/home/$RUNNER_USER/runs"
chmod 750 "/home/$ADMIN_USER" "/home/$RUNNER_USER"

echo "=== [4/6] Cloning AWKT into $INSTALL_DIR and building .venv ==="
if [[ ! -d "$INSTALL_DIR/.git" ]]; then
    mkdir -p "$INSTALL_DIR"
    chown "$ADMIN_USER:$ADMIN_USER" "$INSTALL_DIR"
    sudo -u "$ADMIN_USER" git clone "$REPO_URL" "$INSTALL_DIR"
else
    echo "  $INSTALL_DIR already exists; skipping clone."
fi

if [[ ! -x "$INSTALL_DIR/.venv/bin/python" ]]; then
    sudo -u "$ADMIN_USER" python3 -m venv "$INSTALL_DIR/.venv"
fi
sudo -u "$ADMIN_USER" "$INSTALL_DIR/.venv/bin/pip" install --upgrade pip
sudo -u "$ADMIN_USER" "$INSTALL_DIR/.venv/bin/pip" install -e "$INSTALL_DIR[agent]"
sudo -u "$ADMIN_USER" "$INSTALL_DIR/.venv/bin/python" "$INSTALL_DIR/scripts/generate_skill_api.py"

echo "=== [5/6] Locking read-only permissions on $INSTALL_DIR for $RUNNER_USER ==="
chown -R "$ADMIN_USER:$ADMIN_USER" "$INSTALL_DIR"
chmod -R a+rX,go-w "$INSTALL_DIR"

echo "=== [6/6] Installing systemd unit & environment template ==="
if [[ ! -f /etc/awkt-telegram.env ]]; then
    cp "$INSTALL_DIR/scripts/deploy/awkt-telegram.env.example" /etc/awkt-telegram.env
    chmod 600 /etc/awkt-telegram.env
fi
cp "$INSTALL_DIR/scripts/deploy/awkt-telegram.service" /etc/systemd/system/awkt-telegram.service
systemctl daemon-reload

cat <<EOF

Provisioning complete! Next steps:
  1. Authenticate Gemini CLI (one-time Google OAuth login per role):
       sudo -iu $ADMIN_USER gemini
       sudo -iu $RUNNER_USER gemini
     (Open the printed OAuth URL in your browser and paste the code back.)
  2. Edit /etc/awkt-telegram.env with your BotFather token and Telegram user IDs:
       sudo nano /etc/awkt-telegram.env
  3. Enable and start the Telegram bridge:
       sudo systemctl enable --now awkt-telegram
       sudo journalctl -u awkt-telegram -f
EOF
