from __future__ import annotations

import jwt
import pytest

from entkb.config import ConfigError, Settings
from entkb.security import (
    ALGORITHM,
    AuthError,
    decode_token,
    hash_password,
    verify_password,
)

from conftest import TEST_SECRET


def test_password_hash_roundtrip():
    stored = hash_password("correct horse")
    assert stored.startswith("scrypt$") and "correct horse" not in stored
    assert verify_password("correct horse", stored)
    assert not verify_password("wrong", stored)
    assert not verify_password("correct horse", "garbage")
    assert hash_password("correct horse") != stored  # salted


def test_service_refuses_weak_or_missing_secret(monkeypatch):
    with pytest.raises(ConfigError):
        Settings(jwt_secret="short", database_url="sqlite://")
    monkeypatch.delenv("ENTKB_JWT_SECRET", raising=False)
    with pytest.raises(ConfigError):
        Settings.from_env()


def test_login_returns_token_with_groups(api, client):
    headers = api.headers("frank@acme.example")
    me = client.get("/me", headers=headers).json()
    assert me == {
        "email": "frank@acme.example",
        "tenant_id": "acme",
        "groups": ["all-staff", "finance", "finance-leads", "managers"],
        "is_admin": False,
    }
    claims = jwt.decode(headers["Authorization"].split()[1], TEST_SECRET, [ALGORITHM],
                        audience="entkb-api")
    assert claims["tid"] == "acme" and claims["groups"] == me["groups"]
    assert claims["exp"] - claims["iat"] == 30 * 60


def test_bad_password_and_unknown_user_are_indistinguishable(client, seed_data):
    wrong = client.post("/auth/token", data={"username": "alice@acme.example", "password": "nope"})
    unknown = client.post("/auth/token", data={"username": "ghost@acme.example", "password": "nope"})
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json() == {"detail": "Not authenticated"}


def test_disabled_account_cannot_log_in_or_use_old_token(api, client, kb):
    from entkb.db import User
    from sqlalchemy import select

    headers = api.headers("alice@acme.example")
    with kb.sessions.begin() as session:
        session.scalar(select(User).where(User.email == "alice@acme.example")).is_active = False
    assert client.get("/me", headers=headers).status_code == 401
    retry = client.post(
        "/auth/token", data={"username": "alice@acme.example", "password": api.password}
    )
    assert retry.status_code == 401


def test_decode_rejects_unsigned_and_foreign_tokens(kb):
    claims = {"sub": "x", "tid": "acme", "groups": ["executives"], "tv": 1, "iss": "entkb",
              "aud": "entkb-api", "iat": 1, "exp": 4102444800}
    for token in (
        jwt.encode(claims, None, algorithm="none"),
        jwt.encode(claims, "some-other-key-0123456789abcdef0123456789", ALGORITHM),
        jwt.encode(claims, TEST_SECRET, "HS512"),  # right key, algorithm not on the allow-list
    ):
        with pytest.raises(AuthError):
            decode_token(token, kb.settings)
    assert decode_token(jwt.encode(claims, TEST_SECRET, ALGORITHM), kb.settings)["tid"] == "acme"


def test_unauthenticated_request_gets_401_before_body_validation(client):
    response = client.post("/ask", json={"nonsense": True})
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
