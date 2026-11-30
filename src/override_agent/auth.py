"""Sign-in for the web app, and one private workspace + database per user.

* Passwords are never stored: only a salted PBKDF2-SHA256 hash (310,000 rounds), compared in constant time.
* 5 wrong passwords lock the account for 15 minutes. A signed-in session ends after 8 idle hours.
* Every user gets <workspace>/users/<username>/ with their own uploads, weekly runs, ledger and SQL track record
  (track_record.sqlite), so nobody sees anyone else's data.
* Accounts live in <workspace>/users.json. Create them in the app ("Create account", if allowed) or from a terminal:
      agent-demanding-planner add-user rohan
  Self sign-up can be switched off: OVERRIDE_AGENT_ALLOW_SIGNUP=false (environment or config/secrets.yaml).

This protects the data on a shared computer or office network. To put the app on the internet, run it behind HTTPS
(a reverse proxy such as nginx or IIS with a certificate): the sign-in form itself does not encrypt the connection.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import time
from pathlib import Path

ITERATIONS = 310_000
MAX_FAILS = 5
LOCK_SECONDS = 15 * 60
SESSION_IDLE_SECONDS = 8 * 3600
USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{2,31}$")


def _hash(password: str, salt: bytes, iterations: int = ITERATIONS) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations).hex()


def password_problem(password: str) -> str | None:
    if len(password) < 8:
        return "Use at least 8 characters."
    if not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
        return "Use at least one letter and one number."
    return None


def normalise(username: str) -> str:
    return (username or "").strip().lower()


def signup_allowed() -> bool:
    v = os.environ.get("OVERRIDE_AGENT_ALLOW_SIGNUP")
    if v is None:
        try:
            from .agent.llm import load_secrets
            v = load_secrets().get("OVERRIDE_AGENT_ALLOW_SIGNUP")
        except Exception:
            v = None
    return str(v if v is not None else "true").strip().lower() not in ("0", "false", "no", "off")


class UserStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "users.json"

    # -------------------------------------------------------------- storage
    def _load(self) -> dict:
        if not self.path.exists():
            return {}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _save(self, data: dict) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        tmp.replace(self.path)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    # -------------------------------------------------------------- accounts
    def users(self) -> list[str]:
        return sorted(self._load())

    def exists(self, username: str) -> bool:
        return normalise(username) in self._load()

    def create(self, username: str, password: str, display_name: str = "") -> tuple[bool, str]:
        u = normalise(username)
        if not USERNAME_RE.match(u):
            return False, "Username: 3-32 characters, lowercase letters, digits, dot, dash or underscore."
        prob = password_problem(password)
        if prob:
            return False, prob
        data = self._load()
        if u in data:
            return False, "That username is taken."
        salt = secrets.token_bytes(16)
        data[u] = {"salt": salt.hex(), "hash": _hash(password, salt), "iterations": ITERATIONS,
                   "display_name": display_name.strip() or u, "created": int(time.time()), "fails": 0, "locked_until": 0}
        self._save(data)
        self.workspace(u).mkdir(parents=True, exist_ok=True)
        return True, "Account created."

    def verify(self, username: str, password: str) -> tuple[bool, str]:
        u = normalise(username)
        data = self._load()
        rec = data.get(u)
        if rec is None:
            _hash(password or "x", b"0" * 16)                    # same time as a real check: no username probing
            return False, "Wrong username or password."
        now = time.time()
        if rec.get("locked_until", 0) > now:
            mins = int((rec["locked_until"] - now) // 60) + 1
            return False, f"Too many wrong passwords. Try again in {mins} minute(s)."
        ok = hmac.compare_digest(_hash(password or "", bytes.fromhex(rec["salt"]), rec.get("iterations", ITERATIONS)), rec["hash"])
        if ok:
            rec["fails"], rec["locked_until"], rec["last_login"] = 0, 0, int(now)
        else:
            rec["fails"] = rec.get("fails", 0) + 1
            if rec["fails"] >= MAX_FAILS:
                rec["fails"], rec["locked_until"] = 0, now + LOCK_SECONDS
        data[u] = rec
        self._save(data)
        return (True, "Signed in.") if ok else (False, "Wrong username or password.")

    def set_password(self, username: str, password: str) -> tuple[bool, str]:
        u = normalise(username)
        data = self._load()
        if u not in data:
            return False, "No such user."
        prob = password_problem(password)
        if prob:
            return False, prob
        salt = secrets.token_bytes(16)
        data[u].update({"salt": salt.hex(), "hash": _hash(password, salt), "iterations": ITERATIONS, "fails": 0, "locked_until": 0})
        self._save(data)
        return True, "Password changed."

    def delete(self, username: str) -> bool:
        data = self._load()
        if normalise(username) in data:
            del data[normalise(username)]
            self._save(data)
            return True
        return False

    def display_name(self, username: str) -> str:
        return self._load().get(normalise(username), {}).get("display_name", username)

    def workspace(self, username: str) -> Path:
        """This user's private folder: uploads, weekly runs, ledger, track_record.sqlite."""
        return self.root / "users" / normalise(username)
