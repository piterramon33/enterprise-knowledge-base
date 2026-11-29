"""Password hashing, token issue/verification, and the Principal.

A Principal is the only thing the retrieval layer accepts as proof of who is
asking. It is built here, from a verified token, and nowhere else - request
bodies and query strings never contribute to it.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import jwt

from .config import Settings
from .db import User

ALGORITHM = "HS256"

_SCRYPT_N, _SCRYPT_R, _SCRYPT_P, _SCRYPT_LEN = 2**14, 8, 1, 32


class AuthError(Exception):
    """Authentication failed. `reason` is for the audit log, never the client."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Principal:
    user_id: str
    tenant_id: str
    email: str
    groups: frozenset[str]
    is_admin: bool = False


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode(), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=_SCRYPT_LEN
    )
    enc = lambda b: base64.b64encode(b).decode()  # noqa: E731
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${enc(salt)}${enc(digest)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt_b64, digest_b64 = stored.split("$")
        if scheme != "scrypt":
            return False
        salt, expected = base64.b64decode(salt_b64), base64.b64decode(digest_b64)
        digest = hashlib.scrypt(
            password.encode(), salt=salt, n=int(n), r=int(r), p=int(p), dklen=len(expected)
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(digest, expected)


# Verified against when the account does not exist, so that an unknown email
# costs the same time as a wrong password.
_DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


def check_credentials(user: User | None, password: str) -> bool:
    if user is None:
        verify_password(password, _DUMMY_HASH)
        return False
    return verify_password(password, user.password_hash) and user.is_active


def issue_token(user: User, settings: Settings, *, now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    claims = {
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
        "sub": user.id,
        "tid": user.tenant_id,
        "email": user.email,
        "groups": sorted(user.groups),
        "adm": bool(user.is_admin),
        "tv": user.token_version,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=settings.token_ttl_minutes)).timestamp()),
    }
    return jwt.encode(claims, settings.jwt_secret, algorithm=ALGORITHM)


def decode_token(token: str, settings: Settings) -> dict:
    """Verify signature, expiry, issuer and audience. Raises AuthError."""
    try:
        claims = jwt.decode(
            token,
            settings.jwt_secret,
            # Pinned: the token's own header never chooses the algorithm, which
            # is what closes the alg=none and key-confusion attacks.
            algorithms=[ALGORITHM],
            issuer=settings.jwt_issuer,
            audience=settings.jwt_audience,
            options={"require": ["exp", "iat", "sub", "iss", "aud"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthError("token_expired") from exc
    except jwt.InvalidTokenError as exc:
        raise AuthError(f"token_invalid:{type(exc).__name__}") from exc

    groups = claims.get("groups")
    if (
        not isinstance(claims.get("tid"), str)
        or not isinstance(claims.get("tv"), int)
        or not isinstance(groups, list)
        or not all(isinstance(g, str) for g in groups)
    ):
        raise AuthError("token_malformed_claims")
    return claims


def principal_from_claims(claims: dict, user: User | None) -> Principal:
    """Bind verified claims to the live account.

    The signature proves the token was ours when issued; this proves it is
    still current. Groups come from the token, and `tv` guarantees they match
    what the account holds now.
    """
    if user is None or not user.is_active:
        raise AuthError("account_missing_or_disabled")
    if user.tenant_id != claims["tid"]:
        raise AuthError("tenant_mismatch")
    if user.token_version != claims["tv"]:
        raise AuthError("token_superseded")
    if set(claims["groups"]) != set(user.groups or []) or bool(claims.get("adm")) != bool(
        user.is_admin
    ):
        # Cannot happen with tokens this service issued; refuses anything that
        # claims more (or less) than the account holds.
        raise AuthError("claims_mismatch")
    return Principal(
        user_id=user.id,
        tenant_id=claims["tid"],
        email=user.email,
        groups=frozenset(claims["groups"]),
        is_admin=bool(claims.get("adm", False)),
    )
