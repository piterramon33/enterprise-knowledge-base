"""Append-only audit log with a per-tenant hash chain.

Every row stores the hash of the row before it in the same chain, so editing or
deleting a past row breaks verification from that point on. This makes
tampering evident; it does not make it impossible (someone with write access to
the table can rebuild the whole chain), so ship the rows to write-once storage
if you need that guarantee.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from typing import Any, Iterable

from sqlalchemy import select, text
from sqlalchemy.orm import sessionmaker

from .db import AuditEvent, utcnow
from .security import Principal

GENESIS = "0" * 64
SYSTEM_CHAIN = "_system"  # events with no authenticated tenant


@dataclass(frozen=True)
class ChainCheck:
    chain: str
    ok: bool
    checked: int
    first_bad_id: int | None = None


def _digest(prev_hash: str, row: dict[str, Any]) -> str:
    body = json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(f"{prev_hash}\n{body}".encode()).hexdigest()


def _hashed_fields(event: AuditEvent) -> dict[str, Any]:
    return {
        "chain": event.chain,
        "ts": event.ts,
        "request_id": event.request_id,
        "actor_id": event.actor_id,
        "actor_email": event.actor_email,
        "actor_groups": list(event.actor_groups or []),
        "action": event.action,
        "outcome": event.outcome,
        "query": event.query,
        "retrieved": list(event.retrieved or []),
        "used_doc_ids": list(event.used_doc_ids or []),
        "detail": dict(event.detail or {}),
        "latency_ms": f"{event.latency_ms:.3f}",
    }


class AuditLog:
    def __init__(self, session_factory: sessionmaker) -> None:
        self._sessions = session_factory
        self._lock = threading.Lock()

    def record(
        self,
        *,
        action: str,
        outcome: str,
        tenant_id: str | None = None,
        principal: Principal | None = None,
        actor_email: str = "",
        request_id: str = "",
        query: str = "",
        retrieved: Iterable[dict[str, Any]] = (),
        used_doc_ids: Iterable[str] = (),
        detail: dict[str, Any] | None = None,
        latency_ms: float = 0.0,
    ) -> int:
        chain = (principal.tenant_id if principal else tenant_id) or SYSTEM_CHAIN
        event = AuditEvent(
            chain=chain,
            ts=utcnow().isoformat(timespec="microseconds"),
            request_id=request_id,
            actor_id=principal.user_id if principal else "",
            actor_email=principal.email if principal else actor_email,
            actor_groups=sorted(principal.groups) if principal else [],
            action=action,
            outcome=outcome,
            query=query,
            retrieved=list(retrieved),
            used_doc_ids=list(used_doc_ids),
            detail=detail or {},
            latency_ms=round(float(latency_ms), 3),
        )
        # The in-process lock orders appends within one worker; the advisory
        # lock does the same across workers on Postgres.
        with self._lock, self._sessions.begin() as session:
            if session.get_bind().dialect.name == "postgresql":
                session.execute(
                    text("SELECT pg_advisory_xact_lock(hashtext(:chain))"), {"chain": chain}
                )
            previous = session.scalar(
                select(AuditEvent.hash)
                .where(AuditEvent.chain == chain)
                .order_by(AuditEvent.id.desc())
                .limit(1)
            )
            event.prev_hash = previous or GENESIS
            event.hash = _digest(event.prev_hash, _hashed_fields(event))
            session.add(event)
            session.flush()
            return event.id

    def events(
        self, chain: str, *, limit: int = 100, action: str | None = None
    ) -> list[AuditEvent]:
        stmt = select(AuditEvent).where(AuditEvent.chain == chain)
        if action:
            stmt = stmt.where(AuditEvent.action == action)
        with self._sessions() as session:
            return list(session.scalars(stmt.order_by(AuditEvent.id.desc()).limit(limit)))

    def by_request(self, request_id: str) -> list[AuditEvent]:
        with self._sessions() as session:
            return list(
                session.scalars(select(AuditEvent).where(AuditEvent.request_id == request_id))
            )

    def verify(self, chain: str) -> ChainCheck:
        expected_prev = GENESIS
        checked = 0
        with self._sessions() as session:
            rows = session.scalars(
                select(AuditEvent).where(AuditEvent.chain == chain).order_by(AuditEvent.id)
            )
            for event in rows:
                checked += 1
                if event.prev_hash != expected_prev or event.hash != _digest(
                    event.prev_hash, _hashed_fields(event)
                ):
                    return ChainCheck(chain, False, checked, event.id)
                expected_prev = event.hash
        return ChainCheck(chain, True, checked)
