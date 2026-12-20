#!/usr/bin/env python3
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

"""Zero-dependency Telegram long-polling bridge for dual-role AWKT Gemini CLI agents.

Routes allowlisted Telegram users to isolated Linux accounts:
- ``ADMIN_TG_IDS`` -> ``ADMIN_OS_USER`` (``AWKT_AGENT_ROLE=admin``): may run ``/update``.
- ``USER_TG_IDS``  -> ``RUNNER_OS_USER`` (``AWKT_AGENT_ROLE=user``): read-only AWKT/venv.

No inbound firewall ports or external Python packages are required (uses Python stdlib only).
"""

from __future__ import annotations

import json
import logging
import mimetypes
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("awkt.telegram")


def _parse_id_set(raw: str) -> Set[int]:
    out: Set[int] = set()
    for item in raw.split(","):
        s = item.strip()
        if s:
            out.add(int(s))
    return out


class TelegramClient:
    """Minimal Telegram Bot API client using stdlib urllib (long polling + multipart upload)."""

    def __init__(self, token: str) -> None:
        self.base_url = f"https://api.telegram.org/bot{token}"
        self.file_url = f"https://api.telegram.org/file/bot{token}"

    def call_json(self, method: str, payload: Dict[str, Any], timeout: int = 60) -> Dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/{method}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def send_text(self, chat_id: int, text: str) -> None:
        # Telegram enforces a 4096-character limit per message
        text = text.strip() or "(empty response)"
        chunk_size = 3900
        for i in range(0, len(text), chunk_size):
            chunk = text[i : i + chunk_size]
            try:
                self.call_json("sendMessage", {"chat_id": chat_id, "text": chunk})
            except Exception as exc:
                log.warning("sendMessage failed for chat %s: %s", chat_id, exc)

    def send_file(self, chat_id: int, path: Path, as_photo: bool = False, caption: str = "") -> None:
        method = "sendPhoto" if as_photo else "sendDocument"
        field_name = "photo" if as_photo else "document"
        boundary = f"----AWKTBoundary{uuid.uuid4().hex}"
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"

        parts: List[bytes] = []
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"chat_id\"\r\n\r\n{chat_id}\r\n".encode("utf-8")
        )
        if caption:
            parts.append(
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"caption\"\r\n\r\n{caption[:1000]}\r\n".encode(
                    "utf-8"
                )
            )
        parts.append(
            (
                f"--{boundary}\r\n"
                f"Content-Disposition: form-data; name=\"{field_name}\"; filename=\"{path.name}\"\r\n"
                f"Content-Type: {mime}\r\n\r\n"
            ).encode("utf-8")
        )
        parts.append(path.read_bytes())
        parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
        body = b"".join(parts)

        req = urllib.request.Request(
            f"{self.base_url}/{method}",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            resp.read()

    def download_file(self, file_id: str, dest_dir: Path, fallback_name: str) -> Path:
        info = self.call_json("getFile", {"file_id": file_id})
        file_path = info["result"]["file_path"]
        name = Path(file_path).name or fallback_name
        dest = dest_dir / f"{int(time.time())}_{name}"
        url = f"{self.file_url}/{urllib.parse.quote(file_path)}"
        with urllib.request.urlopen(url, timeout=60) as resp:
            dest.write_bytes(resp.read())
        return dest


def _find_latest_monitor_dir(run_root: Path) -> Optional[Path]:
    candidates = sorted(
        run_root.rglob("status.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0].parent if candidates else None


def _format_status(mon_dir: Path) -> str:
    data = json.loads((mon_dir / "status.json").read_text(encoding="utf-8"))
    lines = [
        f"Run: {mon_dir}",
        f"State: {data.get('state', 'unknown')} | Phase: {data.get('phase', '-')}",
        f"Iter: {data.get('iteration', '-')} | Residual: {data.get('residual', '-')} (rel={data.get('rel_residual', '-')})",
        f"Updated: {data.get('timestamp', '-')}",
    ]
    if data.get("note"):
        lines.append(f"Note: {data['note']}")
    return "\n".join(lines)


def _run_as_user(
    os_user: str,
    cmd: List[str],
    cwd: Path,
    extra_env: Dict[str, str],
    timeout_s: int = 900,
) -> Tuple[int, str]:
    env_pairs = [f"{k}={v}" for k, v in extra_env.items()]
    full_cmd = ["sudo", "-n", "-u", os_user, "env", *env_pairs, *cmd]
    proc = subprocess.run(
        full_cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return proc.returncode, output.strip()


def _snapshot_artifacts(work_dir: Path) -> Dict[Path, float]:
    exts = {".png", ".svg", ".pdf", ".md"}
    return {
        p: p.stat().st_mtime
        for p in work_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in exts
    }


def main() -> int:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        log.error("TELEGRAM_BOT_TOKEN is not set.")
        return 1

    admin_ids = _parse_id_set(os.environ.get("ADMIN_TG_IDS", ""))
    user_ids = _parse_id_set(os.environ.get("USER_TG_IDS", ""))
    if not admin_ids and not user_ids:
        log.error("At least one of ADMIN_TG_IDS or USER_TG_IDS must be set.")
        return 1

    awkt_repo = Path(os.environ.get("AWKT_REPO", "/opt/awkt"))
    gemini_bin = os.environ.get("GEMINI_BIN", "gemini")
    admin_os_user = os.environ.get("ADMIN_OS_USER", "awkt-admin")
    runner_os_user = os.environ.get("RUNNER_OS_USER", "awkt-user")
    admin_run_dir = Path(os.environ.get("ADMIN_RUN_DIR", f"/home/{admin_os_user}/runs"))
    user_run_dir = Path(os.environ.get("USER_RUN_DIR", f"/home/{runner_os_user}/runs"))
    agent_timeout = int(os.environ.get("AGENT_TIMEOUT_SECONDS", "900"))

    tg = TelegramClient(token)
    offset = 0
    log.info(
        "AWKT Telegram bridge started (admins=%s, users=%s, repo=%s)",
        sorted(admin_ids),
        sorted(user_ids),
        awkt_repo,
    )

    while True:
        try:
            resp = tg.call_json(
                "getUpdates",
                {"offset": offset, "timeout": 30, "allowed_updates": ["message"]},
                timeout=45,
            )
            for upd in resp.get("result", []):
                offset = upd["update_id"] + 1
                msg = upd.get("message") or {}
                sender = msg.get("from") or {}
                uid = sender.get("id")
                chat_id = (msg.get("chat") or {}).get("id")
                if uid is None or chat_id is None:
                    continue

                if uid in admin_ids:
                    role = "admin"
                    os_user = admin_os_user
                    base_run = admin_run_dir
                elif uid in user_ids:
                    role = "user"
                    os_user = runner_os_user
                    base_run = user_run_dir
                else:
                    log.warning("Rejected unauthorized Telegram user id=%s", uid)
                    continue

                chat_dir = base_run / f"chat_{chat_id}"
                chat_dir.mkdir(parents=True, exist_ok=True)
                subprocess.run(["chown", f"{os_user}:{os_user}", str(chat_dir)], check=False)

                text = (msg.get("text") or msg.get("caption") or "").strip()

                # Built-in commands
                if text.startswith("/start") or text.startswith("/help"):
                    cmds = [
                        f"AWKT Agent ready (role: {role}).",
                        "Send a prompt, sketch, or photo to mesh and simulate.",
                        "Commands:",
                        "  /status — check latest SolverMonitor status.json",
                        "  /stop   — request graceful stop via control.json",
                    ]
                    if role == "admin":
                        cmds.append("  /update — pull latest AWKT & rebuild skill references")
                    tg.send_text(chat_id, "\n".join(cmds))
                    continue

                if text.startswith("/status"):
                    mon = _find_latest_monitor_dir(chat_dir) or _find_latest_monitor_dir(base_run)
                    if mon is None:
                        tg.send_text(chat_id, "No active or recent SolverMonitor status.json found.")
                    else:
                        tg.send_text(chat_id, _format_status(mon))
                    continue

                if text.startswith("/stop"):
                    mon = _find_latest_monitor_dir(chat_dir) or _find_latest_monitor_dir(base_run)
                    if mon is None:
                        tg.send_text(chat_id, "No SolverMonitor directory found to stop.")
                    else:
                        ctrl = mon / "control.json"
                        ctrl.write_text(json.dumps({"stop_gracefully": True}, indent=2), encoding="utf-8")
                        subprocess.run(["chown", f"{os_user}:{os_user}", str(ctrl)], check=False)
                        tg.send_text(chat_id, f"Sent stop_gracefully=true to {ctrl}")
                    continue

                if text.startswith("/update"):
                    if role != "admin":
                        tg.send_text(chat_id, "Unauthorized: only admin can update AWKT.")
                        continue
                    tg.send_text(chat_id, "Updating AWKT from GitHub and rebuilding skill references...")
                    rc, out = _run_as_user(
                        admin_os_user,
                        [str(awkt_repo / "scripts" / "update_awkt.sh")],
                        cwd=awkt_repo,
                        extra_env={"AWKT_AGENT_ROLE": "admin"},
                        timeout_s=600,
                    )
                    status_lbl = "Update succeeded" if rc == 0 else f"Update failed (rc={rc})"
                    tg.send_text(chat_id, f"{status_lbl}:\n{out[-3000:]}")
                    continue

                # Download any incoming photo or document
                attachments: List[Path] = []
                if msg.get("photo"):
                    best_photo = msg["photo"][-1]
                    p = tg.download_file(best_photo["file_id"], chat_dir, "photo.jpg")
                    subprocess.run(["chown", f"{os_user}:{os_user}", str(p)], check=False)
                    attachments.append(p)
                if msg.get("document"):
                    doc = msg["document"]
                    p = tg.download_file(doc["file_id"], chat_dir, doc.get("file_name", "upload.bin"))
                    subprocess.run(["chown", f"{os_user}:{os_user}", str(p)], check=False)
                    attachments.append(p)

                if not text and not attachments:
                    continue

                skill_path = awkt_repo / "skills" / "awkt" / "SKILL.md"
                prompt_lines = [
                    f"Follow the AWKT skill instructions in {skill_path}.",
                    f"Your role is AWKT_AGENT_ROLE={role}.",
                    f"Use Python interpreter: {awkt_repo}/.venv/bin/python",
                    f"Write all run scripts and outputs inside: {chat_dir}",
                ]
                if attachments:
                    prompt_lines.append("User attached file(s): " + ", ".join(str(a) for a in attachments))
                prompt_lines.append("User request:\n" + (text or "Analyze the attached image/file."))
                full_prompt = "\n".join(prompt_lines)

                tg.send_text(chat_id, f"Running AWKT agent ({role})...")
                before = _snapshot_artifacts(chat_dir)
                rc, out = _run_as_user(
                    os_user,
                    [gemini_bin, "--yolo", "-p", full_prompt],
                    cwd=chat_dir,
                    extra_env={
                        "AWKT_AGENT_ROLE": role,
                        "AWKT_REPO": str(awkt_repo),
                    },
                    timeout_s=agent_timeout,
                )
                if rc != 0:
                    tg.send_text(chat_id, f"Agent exited with code {rc}:\n{out[-3000:]}")
                else:
                    tg.send_text(chat_id, out[-3800:] if out else "Done.")

                # Send back newly created/updated figures and reports
                after = _snapshot_artifacts(chat_dir)
                new_files = sorted(
                    [p for p, mt in after.items() if p not in before or mt > before[p]],
                    key=lambda p: p.stat().st_mtime,
                )
                for art in new_files[:6]:
                    try:
                        tg.send_file(chat_id, art, as_photo=(art.suffix.lower() == ".png"), caption=art.name)
                    except Exception as exc:
                        log.warning("Failed sending %s: %s", art, exc)

        except urllib.error.URLError as exc:
            log.warning("Telegram poll network error: %s", exc)
            time.sleep(5)
        except Exception as exc:
            log.exception("Unexpected error in poll loop: %s", exc)
            time.sleep(5)


if __name__ == "__main__":
    raise SystemExit(main())
