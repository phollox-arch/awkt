# AWKT Headless VPS & Telegram Deployment Guide

Deploy AWKT on an Ubuntu/Debian VPS (including **Oracle Cloud Always Free ARM64 Ampere A1** with 12 GB RAM) as a **dual-role Telegram-accessible engineering agent** — no open inbound firewall ports, no domain/TLS setup, and zero external Python bot dependencies.

## Architecture & Security Model

| Role | Telegram Allowlist | Linux User | `AWKT_AGENT_ROLE` | Permissions |
|---|---|---|---|---|
| **Admin** (you) | `ADMIN_TG_IDS` | `awkt-admin` | `admin` | Owns `/opt/awkt` & `.venv`; may run `/update` (`scripts/update_awkt.sh` — pull-only `--ff-only` + skill rebuild + `pytest`) |
| **User** (collaborator) | `USER_TG_IDS` | `awkt-user` | `user` | **Read/execute only** on `/opt/awkt` & `.venv` (`go-w`); **cannot** run `pip`, `git` writes, or edit code. Writable only inside `/home/awkt-user/runs/` |

Because `/opt/awkt` and `/opt/awkt/.venv` are owned by `awkt-admin` with `chmod -R a+rX,go-w`, the Linux kernel enforces read-only isolation for `awkt-user` independently of prompt instructions.

## Files in `scripts/deploy/`

- `provision_vps.sh` — One-shot Ubuntu/Debian bootstrap (Python, Node.js 22 LTS, `@google/gemini-cli`, `rclone`, `awkt-admin`/`awkt-user`, `/opt/awkt/.venv` with `.[agent]`, read-only permissions, `systemd` unit).
- `telegram_bridge.py` — Zero-dependency Python stdlib Telegram long-polling bridge routing allowlisted users to their isolated OS user + Gemini CLI with `skills/awkt/SKILL.md`.
- `awkt-telegram.env.example` — Template for `/etc/awkt-telegram.env` (`chmod 600`).
- `awkt-telegram.service` — `systemd` service unit for auto-start and crash recovery.
- `offload_vtu.sh` — Optional `rclone` helper to push heavy `.vtu`/`.pvd`/`.msh` outputs to Oracle Always Free Object Storage (20 GB free).

---

## Step-by-Step Setup

### 1. Provision the VPS
SSH into your fresh Ubuntu/Debian VM and run:
```bash
git clone https://github.com/phollox-arch/awkt.git /tmp/awkt-bootstrap
sudo REPO_URL=https://github.com/phollox-arch/awkt.git /tmp/awkt-bootstrap/scripts/deploy/provision_vps.sh
rm -rf /tmp/awkt-bootstrap
```

### 2. Authenticate Gemini CLI (One-Time Google OAuth Login)
Authenticate each Linux account once so Gemini CLI uses your Google account / subscription tier:
```bash
sudo -iu awkt-admin gemini
sudo -iu awkt-user gemini
```
On a headless VPS, Gemini CLI prints an OAuth URL — open it on your laptop or phone browser, approve access, and paste the verification code back into SSH. Credentials persist in each user's `~/.gemini/`. *(Alternatively, set `GEMINI_API_KEY` in each user's environment if you prefer API-key billing.)*

### 3. Create a Telegram Bot & Configure Allowlists
1. Message `@BotFather` on Telegram → `/newbot` → copy the bot token.
2. Find your numeric Telegram user ID (and your collaborator's) via `@userinfobot`.
3. Edit `/etc/awkt-telegram.env`:
   ```bash
   sudo nano /etc/awkt-telegram.env
   ```
   Fill in `TELEGRAM_BOT_TOKEN`, `ADMIN_TG_IDS`, and `USER_TG_IDS`.

### 4. Start the Service
```bash
sudo systemctl enable --now awkt-telegram
sudo journalctl -u awkt-telegram -f
```

### 5. Telegram Commands
- Send any **text prompt, photo, or sketch** → runs Gemini CLI with `skills/awkt/SKILL.md` in your isolated run directory and returns an inline summary plus generated `.png`/`.svg`/`.pdf`/`.md` attachments.
- `/status` — reads the latest `SolverMonitor` `status.json`.
- `/stop` — writes `{"stop_gracefully": true}` to `control.json`.
- `/update` *(admin only)* — runs `/opt/awkt/scripts/update_awkt.sh` (`git pull --ff-only`, conditional `pip install -e .`, `generate_skill_api.py`, and `pytest -q`).

### 6. Optional: Offload `.vtu` Files to Oracle Object Storage
Configure an `rclone` remote once (`rclone config`), then push and optionally prune local `.vtu`/`.pvd` files:
```bash
/opt/awkt/scripts/deploy/offload_vtu.sh /home/awkt-user/runs/chat_12345 oci:awkt-results/case01 --prune
```
