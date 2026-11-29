"""Utilisateurs fictifs (config/utilisateurs.yaml), mots de passe PBKDF2 et jetons de session signés.

Les groupes d'un utilisateur sont TOUJOURS relus côté serveur depuis le fichier de configuration,
jamais depuis le jeton : un jeton falsifié ne peut pas élargir les droits.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from functools import lru_cache
from typing import Any

import yaml

from ..config import get_settings
from ..schemas import User

# --------------------------------------------------------------------------------------
# Mots de passe et utilisateurs fictifs
# --------------------------------------------------------------------------------------

_PBKDF2_ROUNDS = 200_000


def hash_password(password: str, salt: str | None = None) -> str:
    salt = salt or secrets.token_hex(8)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), _PBKDF2_ROUNDS).hex()
    return f"pbkdf2${salt}${digest}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, salt, _digest = stored.split("$", 2)
    except ValueError:
        return False
    return hmac.compare_digest(hash_password(password, salt), stored)


@lru_cache
def load_users() -> dict[str, dict[str, Any]]:
    path = get_settings().users_file
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return data.get("users", {})


def authenticate(username: str, password: str) -> User | None:
    record = load_users().get(username)
    if not record or not verify_password(password, record.get("password", "")):
        return None
    return User(username=username, display_name=record.get("display_name", username),
                role=record.get("role", "technicien"), groups=list(record.get("groups", [])))


def get_user(username: str) -> User | None:
    record = load_users().get(username)
    if not record:
        return None
    return User(username=username, display_name=record.get("display_name", username),
                role=record.get("role", "technicien"), groups=list(record.get("groups", [])))


# --------------------------------------------------------------------------------------
# Jetons signés (format compact : base64(payload).signature)
# --------------------------------------------------------------------------------------


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(data: str) -> bytes:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))


def sign(payload: dict[str, Any], secret: str) -> str:
    body = _b64(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())
    signature = _b64(hmac.new(secret.encode(), body.encode(), hashlib.sha256).digest())
    return f"{body}.{signature}"


def unsign(token: str, secret: str) -> dict[str, Any] | None:
    try:
        body, signature = token.split(".", 1)
    except (ValueError, AttributeError):
        return None
    expected = _b64(hmac.new(secret.encode(), body.encode(), hashlib.sha256).digest())
    if not hmac.compare_digest(expected, signature):
        return None
    try:
        payload = json.loads(_unb64(body))
    except ValueError:
        return None
    if payload.get("exp", 0) < time.time():
        return None
    return payload


def issue_user_token(user: User) -> str:
    settings = get_settings()
    return sign({"sub": user.username, "typ": "user", "exp": int(time.time()) + settings.token_ttl_s},
                settings.auth_secret)


def user_from_token(token: str) -> User | None:
    payload = unsign(token, get_settings().auth_secret)
    if not payload or payload.get("typ") != "user":
        return None
    return get_user(payload["sub"])  # les groupes sont relus côté serveur, jamais depuis le jeton

