"""Auth blueprint — Hashed local accounts (public collaborator hosting), LDAP, and dev login."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import ldap3
from flask import Blueprint, flash, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash

from control.async_utils import run_async
from shared.logging import get_logger
from shared.models import User, generate_id

from .helpers import get_config, get_store

bp = Blueprint("auth", __name__, url_prefix="")
log = get_logger("control", "auth")

_FAILED_LOGINS: dict[str, list[float]] = {}
_RATE_WINDOW_SEC = 300.0
_MAX_FAILURES_PER_WINDOW = 10


def _client_ip() -> str:
    return (
        request.headers.get("CF-Connecting-IP")
        or request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        or request.remote_addr
        or "unknown"
    )


def _is_rate_limited(ip: str) -> bool:
    now = time.time()
    recent = [ts for ts in _FAILED_LOGINS.get(ip, []) if (now - ts) < _RATE_WINDOW_SEC]
    _FAILED_LOGINS[ip] = recent
    return len(recent) >= _MAX_FAILURES_PER_WINDOW


def _record_failure(ip: str, username: str) -> None:
    _FAILED_LOGINS.setdefault(ip, []).append(time.time())
    log.warning("auth.login.failed", ip=ip, username=username)


@bp.route("/login", methods=["GET"])
def login_page() -> str:
    return render_template("login.html")


@bp.route("/login", methods=["POST"])
def login_submit():
    username = (request.form.get("username") or "").strip()
    password = request.form.get("password") or ""

    if not username or not password:
        flash("Username and password are required.", "error")
        return redirect(url_for("auth.login_page"))

    ip = _client_ip()
    if _is_rate_limited(ip):
        flash("Too many failed login attempts. Please wait 5 minutes.", "error")
        return redirect(url_for("auth.login_page"))

    config = get_config()
    store = get_store()

    # 1. If hashed local accounts are configured in StateStore, strictly enforce them (safe for public internet!)
    raw_accounts = run_async(store.get_setting("auth.local_accounts"))
    local_accounts: dict = {}
    if raw_accounts:
        try:
            parsed = json.loads(raw_accounts)
            if isinstance(parsed, dict):
                local_accounts = parsed
        except ValueError:
            local_accounts = {}

    user_role: str | None = None
    allowed_projects: list[str] | None = None
    if local_accounts:
        acct = local_accounts.get(username.lower())
        if not acct or not check_password_hash(str(acct.get("password_hash", "")), password):
            _record_failure(ip, username)
            flash("Invalid username or password.", "error")
            return redirect(url_for("auth.login_page"))
        display_name = str(acct.get("display_name") or username)
        user_role = str(acct.get("role") or "collaborator")
        raw_ap = acct.get("allowed_projects")
        if isinstance(raw_ap, list) and raw_ap:
            allowed_projects = [str(x) for x in raw_ap if x]
        _FAILED_LOGINS.pop(ip, None)
    else:
        dev_mode = config.get("auth.dev_mode", False)
        if not dev_mode:
            ldap_server = run_async(store.get_setting("auth.ldap_server")) or config.get("auth.ldap_server", "")
            ldap_domain = run_async(store.get_setting("auth.ldap_domain")) or config.get("auth.ldap_domain", "")

            if not ldap_server:
                flash("LDAP server not configured.", "error")
                return redirect(url_for("auth.login_page"))

            display_name = username
            try:
                server = ldap3.Server(ldap_server, get_info=ldap3.NONE)
                bind_user = f"{ldap_domain}\\{username}" if ldap_domain else username
                conn = ldap3.Connection(server, user=bind_user, password=password, auto_bind=True)
                try:
                    base_dn = ",".join(f"DC={p}" for p in ldap_domain.split(".")) if "." in ldap_domain else f"DC={ldap_domain}"
                    conn.search(base_dn, f"(sAMAccountName={username})", attributes=["displayName"])
                    if conn.entries:
                        dn = conn.entries[0].displayName.value
                        if dn:
                            display_name = dn
                except Exception:
                    pass
                conn.unbind()
            except Exception as exc:
                _record_failure(ip, username)
                err_msg = str(exc)
                if "invalidCredentials" in err_msg or "INVALID_CREDENTIALS" in err_msg:
                    flash("Invalid username or password.", "error")
                else:
                    flash("Could not reach AD server. Please try again later.", "error")
                return redirect(url_for("auth.login_page"))
        else:
            display_name = username

    user = run_async(store.get_user_by_username(username))
    if user is None and not local_accounts and config.get("auth.dev_mode", False) and username.lower() == "swami":
        user = run_async(store.get_user_by_username("dev"))
    if user is None:
        user = User(
            id=generate_id(),
            username=username,
            display_name=display_name,
            created_at=datetime.now(timezone.utc),
        )
        run_async(store.create_user(user))

    session.clear()
    session["user_id"] = user.id
    if user_role:
        session["user_role"] = user_role
    if allowed_projects:
        session["allowed_projects"] = allowed_projects
    log.info("auth.login.succeeded", username=user.username, role=user_role or "default", ip=ip)
    return redirect(url_for("ui.dashboard"))


@bp.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("auth.login_page"))
