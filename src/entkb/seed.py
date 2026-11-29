"""Load the fictional demo tenants, users and documents."""

from __future__ import annotations

import json
from importlib import resources
from typing import Any

from sqlalchemy import select

from .db import User
from .service import KnowledgeBase


def load_seed() -> dict[str, Any]:
    with resources.files("entkb").joinpath("data/seed.json").open(encoding="utf-8") as handle:
        return json.load(handle)


def seed(kb: KnowledgeBase, data: dict[str, Any] | None = None) -> dict[str, int]:
    """Idempotent: existing users are kept, documents are upserted by key."""
    data = data or load_seed()
    counts = {"tenants": 0, "users": 0, "documents": 0}
    for tenant in data["tenants"]:
        kb.create_tenant(tenant["id"], tenant["name"])
        counts["tenants"] += 1
        for user in tenant["users"]:
            with kb.sessions() as session:
                exists = session.scalar(select(User.id).where(User.email == user["email"]))
            if exists:
                continue
            kb.create_user(
                tenant_id=tenant["id"],
                email=user["email"],
                password=data["demo_password"],
                groups=user["groups"],
                display_name=user.get("name", ""),
                department=user.get("department", ""),
                role=user.get("role", ""),
                is_admin=user.get("is_admin", False),
            )
            counts["users"] += 1
        for doc in tenant["documents"]:
            kb.ingest_document(
                tenant_id=tenant["id"],
                doc_key=doc["key"],
                title=doc["title"],
                content=doc["content"],
                allowed_groups=doc["allowed_groups"],
            )
            counts["documents"] += 1
    return counts
