"""Shared fixtures. Everything runs in memory: SQLite and embedded Qdrant."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from entkb.api import create_app
from entkb.config import Settings
from entkb.generation import ExtractiveAnswerer
from entkb.seed import load_seed, seed
from entkb.service import KnowledgeBase

TEST_SECRET = "test-only-signing-key-do-not-reuse-" + "0123456789abcdef" * 3


def make_kb() -> KnowledgeBase:
    settings = Settings(jwt_secret=TEST_SECRET, database_url="sqlite://", answerer="extractive")
    kb = KnowledgeBase.build(settings, answerer=ExtractiveAnswerer())
    seed(kb)
    return kb


@pytest.fixture(scope="session")
def seed_data() -> dict:
    return load_seed()


@pytest.fixture()
def kb():
    """A freshly seeded knowledge base that the test may modify."""
    instance = make_kb()
    yield instance
    instance.close()


@pytest.fixture(scope="module")
def shared_kb():
    """Seeded once per module, for tests that only read."""
    instance = make_kb()
    yield instance
    instance.close()


@pytest.fixture()
def client(kb):
    with TestClient(create_app(kb)) as test_client:
        yield test_client


class Session:
    """Small helper: log in as a seed user and call the API as them."""

    def __init__(self, client: TestClient, password: str) -> None:
        self.client = client
        self.password = password

    def headers(self, email: str) -> dict[str, str]:
        response = self.client.post(
            "/auth/token", data={"username": email, "password": self.password}
        )
        assert response.status_code == 200, response.text
        return {"Authorization": f"Bearer {response.json()['access_token']}"}

    def ask(self, email_or_headers, question: str, top_k: int = 20):
        headers = (
            email_or_headers if isinstance(email_or_headers, dict) else self.headers(email_or_headers)
        )
        return self.client.post("/ask", json={"question": question, "top_k": top_k}, headers=headers)


@pytest.fixture()
def api(client, seed_data) -> Session:
    return Session(client, seed_data["demo_password"])


def doc_id(kb: KnowledgeBase, tenant: str, key: str) -> str:
    from sqlalchemy import select

    from entkb.db import Document

    with kb.sessions() as session:
        return session.scalar(
            select(Document.id).where(Document.tenant_id == tenant, Document.doc_key == key)
        )


def user_id(kb: KnowledgeBase, email: str) -> str:
    from sqlalchemy import select

    from entkb.db import User

    with kb.sessions() as session:
        return session.scalar(select(User.id).where(User.email == email))


def cited_doc_ids(response) -> set[str]:
    return {c["doc_id"] for c in response.json()["citations"]}
