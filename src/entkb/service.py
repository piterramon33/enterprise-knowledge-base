"""The knowledge base: ingestion, permission changes, retrieval and answers.

How a permission change travels
-------------------------------
1. The new access list is committed to the database and the document is
   marked "pending". From this instant a revocation is in force, because every
   retrieval re-checks its hits against the database before using them.
2. The access tags on the document's chunks are rewritten in the vector store
   (a payload update - nothing is re-embedded).
3. The document is marked "synced".

If step 2 fails the document stays "pending": revoked readers are still blocked
by the re-check, newly granted readers simply do not see it yet, and
`reconcile()` finishes the job. Every failure mode errs towards hiding.
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from .audit import AuditLog
from .config import Settings
from .db import Document, Tenant, User, make_engine, make_session_factory
from .embeddings import Embedder, HashingEmbedder
from .generation import NO_ANSWER, Answer, Answerer, ContextChunk, make_answerer
from .security import (
    AuthError,
    Principal,
    check_credentials,
    decode_token,
    hash_password,
    issue_token,
    principal_from_claims,
)
from .vectorstore import AccessFilteredStore, Hit, validate_tenant_id

MAX_GROUPS = 64
MAX_QUESTION_CHARS = 2000
_GROUP_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9:_.\-]{0,63}$")
_PARAGRAPH = re.compile(r"\n\s*\n")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


class InvalidInput(ValueError):
    """Caller-supplied data failed validation. The message is safe to return."""


class Forbidden(Exception):
    """The caller is authenticated but may not perform this action."""


class NotFound(Exception):
    """No such object - or none the caller is allowed to know about."""


@dataclass
class RetrievalResult:
    chunks: list[ContextChunk]
    dropped_stale: int = 0


@dataclass
class Citation:
    doc_id: str
    title: str
    chunk_index: int
    score: float
    snippet: str


@dataclass
class AskResult:
    answer: str
    citations: list[Citation]
    answerer: str
    request_id: str
    warnings: list[str] = field(default_factory=list)


def normalize_groups(groups: Any) -> list[str]:
    if not isinstance(groups, (list, tuple, set, frozenset)) or not all(
        isinstance(g, str) for g in groups
    ):
        raise InvalidInput("groups must be a list of strings")
    cleaned = sorted(set(groups))
    if len(cleaned) > MAX_GROUPS:
        raise InvalidInput(f"at most {MAX_GROUPS} groups")
    for group in cleaned:
        if not _GROUP_NAME.match(group):
            raise InvalidInput(f"invalid group name: {group[:80]!r}")
    return cleaned


def chunk_text(content: str, max_chars: int = 400) -> list[str]:
    """Pack paragraphs into chunks; split oversized paragraphs at sentence ends."""
    pieces: list[str] = []
    for paragraph in _PARAGRAPH.split(content.strip()):
        paragraph = " ".join(paragraph.split())
        if not paragraph:
            continue
        if len(paragraph) <= max_chars:
            pieces.append(paragraph)
            continue
        current = ""
        for sentence in _SENTENCE.split(paragraph):
            while len(sentence) > max_chars:  # one enormous sentence: hard split
                pieces.append(sentence[:max_chars])
                sentence = sentence[max_chars:]
            if current and len(current) + 1 + len(sentence) > max_chars:
                pieces.append(current)
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        if current:
            pieces.append(current)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + 2 + len(piece) > max_chars:
            chunks.append(current)
            current = piece
        else:
            current = f"{current}\n\n{piece}".strip()
    if current:
        chunks.append(current)
    return chunks


def _can_read(doc: Document, principal: Principal) -> bool:
    """The authoritative check, against the database row."""
    return doc.tenant_id == principal.tenant_id and bool(
        set(doc.allowed_groups or []) & principal.groups
    )


class KnowledgeBase:
    def __init__(
        self,
        settings: Settings,
        session_factory: sessionmaker,
        store: AccessFilteredStore,
        embedder: Embedder,
        answerer: Answerer,
        *,
        min_score: float | None = None,
    ) -> None:
        self.settings = settings
        self.sessions = session_factory
        self.store = store
        self.embedder = embedder
        self.answerer = answerer
        self.audit = AuditLog(session_factory)
        # Relevance cut-off (not an access control); each embedder knows its own scale.
        self.min_score = (
            min_score if min_score is not None else getattr(embedder, "min_score", 0.0)
        )
        # Serialises index writes inside this process. Across processes the
        # row lock taken in _sync_* does the same job on Postgres.
        self._index_lock = threading.Lock()

    @classmethod
    def build(
        cls,
        settings: Settings,
        *,
        embedder: Embedder | None = None,
        answerer: Answerer | None = None,
        store: AccessFilteredStore | None = None,
    ) -> "KnowledgeBase":
        embedder = embedder or HashingEmbedder()
        sessions = make_session_factory(make_engine(settings.database_url))
        store = store or AccessFilteredStore.from_settings(settings, embedder.dim)
        return cls(settings, sessions, store, embedder, answerer or make_answerer(settings))

    def close(self) -> None:
        self.store.close()

    # ------------------------------------------------------------------
    # tenants and users
    # ------------------------------------------------------------------

    def create_tenant(self, tenant_id: str, name: str) -> Tenant:
        validate_tenant_id(tenant_id)
        with self.sessions.begin() as session:
            tenant = session.get(Tenant, tenant_id)
            if tenant is None:
                tenant = Tenant(id=tenant_id, name=name)
                session.add(tenant)
        self.store.ensure_tenant(tenant_id)
        return tenant

    def create_user(
        self,
        *,
        tenant_id: str,
        email: str,
        password: str,
        groups: list[str],
        display_name: str = "",
        department: str = "",
        role: str = "",
        is_admin: bool = False,
    ) -> User:
        user = User(
            tenant_id=validate_tenant_id(tenant_id),
            email=email.strip().lower(),
            password_hash=hash_password(password),
            groups=normalize_groups(groups),
            display_name=display_name,
            department=department,
            role=role,
            is_admin=is_admin,
        )
        with self.sessions.begin() as session:
            if session.get(Tenant, tenant_id) is None:
                raise NotFound("tenant")
            session.add(user)
        return user

    def set_user_groups(
        self, actor: Principal, user_id: str, groups: list[str], *, request_id: str = ""
    ) -> User:
        """Change someone's groups. Their existing tokens stop working at once."""
        self._require_admin(actor)
        new_groups = normalize_groups(groups)
        with self.sessions.begin() as session:
            user = session.get(User, user_id)
            if user is None or user.tenant_id != actor.tenant_id:
                raise NotFound("user")
            before = list(user.groups or [])
            user.groups = new_groups
            user.token_version += 1
        self.audit.record(
            action="user.groups_changed",
            outcome="ok",
            principal=actor,
            request_id=request_id,
            detail={"user_id": user_id, "before": before, "after": new_groups},
        )
        return user

    def list_users(self, actor: Principal) -> list[User]:
        self._require_admin(actor)
        with self.sessions() as session:
            return list(
                session.scalars(
                    select(User).where(User.tenant_id == actor.tenant_id).order_by(User.email)
                )
            )

    def login(self, email: str, password: str, *, request_id: str = "") -> str:
        email = email.strip().lower()
        with self.sessions() as session:
            user = session.scalar(select(User).where(User.email == email))
        if not check_credentials(user, password):
            self.audit.record(
                action="auth.login",
                outcome="denied",
                tenant_id=user.tenant_id if user else None,
                actor_email=email[:254],
                request_id=request_id,
            )
            raise AuthError("bad_credentials")
        assert user is not None
        self.audit.record(
            action="auth.login",
            outcome="ok",
            tenant_id=user.tenant_id,
            actor_email=user.email,
            request_id=request_id,
        )
        return issue_token(user, self.settings)

    def authenticate(self, token: str, *, request_id: str = "", path: str = "") -> Principal:
        """Token -> Principal. Every rejection is written to the audit log."""
        user: User | None = None
        try:
            claims = decode_token(token, self.settings)
            with self.sessions() as session:
                user = session.get(User, claims["sub"])
            return principal_from_claims(claims, user)
        except AuthError as exc:
            # Filed under a tenant only when the signature verified and the
            # account really belongs to the tenant the token names. Anything
            # else goes to the system chain, so a bad token can never write an
            # identity into another tenant's log.
            known = user is not None and user.tenant_id == claims.get("tid")
            self.audit.record(
                action="auth.rejected",
                outcome="denied",
                tenant_id=user.tenant_id if known else None,
                actor_email=user.email if known else "",
                request_id=request_id,
                detail={"reason": exc.reason, "path": path},
            )
            raise

    @staticmethod
    def _require_admin(actor: Principal) -> None:
        if not actor.is_admin:
            raise Forbidden("admin role required")

    # ------------------------------------------------------------------
    # documents
    # ------------------------------------------------------------------

    def ingest_document(
        self,
        *,
        tenant_id: str,
        doc_key: str,
        title: str,
        content: str,
        allowed_groups: list[str],
        actor: Principal | None = None,
        request_id: str = "",
    ) -> Document:
        """Create a document, or update the one with the same key in this tenant."""
        if actor is not None:
            self._require_admin(actor)
            if actor.tenant_id != tenant_id:
                raise Forbidden("cross-tenant write")
        groups = normalize_groups(allowed_groups)
        digest = hashlib.sha256(content.encode()).hexdigest()
        with self.sessions.begin() as session:
            if session.get(Tenant, tenant_id) is None:
                raise NotFound("tenant")
            doc = session.scalar(
                select(Document).where(
                    Document.tenant_id == tenant_id, Document.doc_key == doc_key
                )
            )
            created = doc is None
            if doc is None:
                doc = Document(
                    tenant_id=tenant_id,
                    doc_key=doc_key,
                    title=title,
                    content=content,
                    content_hash=digest,
                    allowed_groups=groups,
                    created_by=actor.user_id if actor else "",
                )
                session.add(doc)
            else:
                if doc.content_hash != digest or doc.title != title:
                    doc.content, doc.content_hash, doc.title = content, digest, title
                    doc.content_version += 1
                if list(doc.allowed_groups or []) != groups:
                    doc.allowed_groups = groups
                    doc.acl_version += 1
                doc.index_state = "pending"
            session.flush()
            doc_id = doc.id
        self._sync_document(doc_id)
        self.audit.record(
            action="document.created" if created else "document.updated",
            outcome="ok",
            tenant_id=tenant_id,
            principal=actor,
            request_id=request_id,
            detail={"doc_id": doc_id, "doc_key": doc_key, "allowed_groups": groups},
        )
        return self._load_document(tenant_id, doc_id)

    def set_document_acl(
        self, actor: Principal, doc_id: str, allowed_groups: list[str], *, request_id: str = ""
    ) -> Document:
        self._require_admin(actor)
        groups = normalize_groups(allowed_groups)
        with self.sessions.begin() as session:
            doc = session.get(Document, doc_id)
            if doc is None or doc.tenant_id != actor.tenant_id:
                raise NotFound("document")
            before = list(doc.allowed_groups or [])
            doc.allowed_groups = groups
            doc.acl_version += 1
            doc.index_state = "pending"
        # Committed: the revocation is already effective (see module docstring).
        self.audit.record(
            action="document.acl_changed",
            outcome="ok",
            principal=actor,
            request_id=request_id,
            detail={"doc_id": doc_id, "before": before, "after": groups},
        )
        self._sync_acl(doc_id)
        return self._load_document(actor.tenant_id, doc_id)

    def delete_document(self, actor: Principal, doc_id: str, *, request_id: str = "") -> None:
        self._require_admin(actor)
        with self.sessions.begin() as session:
            doc = session.get(Document, doc_id)
            if doc is None or doc.tenant_id != actor.tenant_id:
                raise NotFound("document")
            doc_key = doc.doc_key
            session.delete(doc)
        # Row first: with the row gone, any chunk that outlives a failed delete
        # below is dropped by the retrieval re-check.
        self.audit.record(
            action="document.deleted",
            outcome="ok",
            principal=actor,
            request_id=request_id,
            detail={"doc_id": doc_id, "doc_key": doc_key},
        )
        with self._index_lock:
            self.store.delete_document(actor.tenant_id, doc_id)

    def _load_document(self, tenant_id: str, doc_id: str) -> Document:
        with self.sessions() as session:
            doc = session.get(Document, doc_id)
        if doc is None or doc.tenant_id != tenant_id:
            raise NotFound("document")
        return doc

    def _sync_document(self, doc_id: str) -> None:
        """Bring the vector store in line with the row: content and access tags."""
        with self._index_lock, self.sessions.begin() as session:
            doc = session.scalar(select(Document).where(Document.id == doc_id).with_for_update())
            if doc is None:
                return
            chunks = chunk_text(doc.content)
            vectors = self.embedder.embed([f"{doc.title}\n{chunk}" for chunk in chunks])
            self.store.upsert_chunks(
                tenant_id=doc.tenant_id,
                doc_id=doc.id,
                title=doc.title,
                allowed_groups=list(doc.allowed_groups or []),
                acl_version=doc.acl_version,
                content_version=doc.content_version,
                chunks=chunks,
                vectors=vectors,
            )
            self.store.delete_other_versions(doc.tenant_id, doc.id, doc.content_version)
            doc.chunk_count = len(chunks)
            doc.index_state = "synced"

    def _sync_acl(self, doc_id: str) -> None:
        """Push the row's current access tags to its chunks. No re-embedding."""
        with self._index_lock, self.sessions.begin() as session:
            doc = session.scalar(select(Document).where(Document.id == doc_id).with_for_update())
            if doc is None:
                return
            self.store.set_document_acl(
                doc.tenant_id, doc.id, list(doc.allowed_groups or []), doc.acl_version
            )
            doc.index_state = "synced"

    def reconcile(self, tenant_id: str | None = None) -> list[str]:
        """Re-sync every document left "pending" by a failed propagation."""
        stmt = select(Document.id).where(Document.index_state != "synced")
        if tenant_id:
            stmt = stmt.where(Document.tenant_id == tenant_id)
        with self.sessions() as session:
            pending = list(session.scalars(stmt))
        for doc_id in pending:
            self._sync_document(doc_id)
        return pending

    def reindex(self, tenant_id: str) -> int:
        """Re-chunk and re-embed every document of a tenant. Returns the count."""
        with self.sessions() as session:
            doc_ids = list(
                session.scalars(select(Document.id).where(Document.tenant_id == tenant_id))
            )
        for doc_id in doc_ids:
            self._sync_document(doc_id)
        return len(doc_ids)

    def list_documents(self, principal: Principal, *, include_all: bool = False) -> list[Document]:
        """Documents the caller may read. Admins may list their tenant's full set
        (titles and access lists, to manage them) by asking for it explicitly."""
        if include_all:
            self._require_admin(principal)
        with self.sessions() as session:
            docs = list(
                session.scalars(
                    select(Document)
                    .where(Document.tenant_id == principal.tenant_id)
                    .order_by(Document.title)
                )
            )
        return docs if include_all else [d for d in docs if _can_read(d, principal)]

    def get_document(self, principal: Principal, doc_id: str, *, request_id: str = "") -> Document:
        """Raises NotFound both when the document does not exist and when the
        caller may not read it, so the two cases cannot be told apart. The audit
        log does tell them apart, which is how probing gets noticed."""
        with self.sessions() as session:
            doc = session.get(Document, doc_id)
        exists_here = doc is not None and doc.tenant_id == principal.tenant_id
        allowed = doc is not None and _can_read(doc, principal)
        self.audit.record(
            action="document.read",
            outcome="ok" if allowed else "denied",
            principal=principal,
            request_id=request_id,
            used_doc_ids=[doc_id] if allowed else [],
            # A document in another tenant is logged exactly like a missing one.
            detail={"doc_id": doc_id[:36], "reason": "" if allowed else
                    ("not_permitted" if exists_here else "not_found")},
        )
        if not allowed:
            raise NotFound("document")
        return doc

    # ------------------------------------------------------------------
    # retrieval and answers
    # ------------------------------------------------------------------

    def retrieve(self, principal: Principal, query: str, top_k: int | None = None) -> RetrievalResult:
        top_k = max(1, min(top_k or self.settings.top_k, self.settings.max_top_k))
        vector = self.embedder.embed([query])[0]
        # Filtered inside the vector store: restricted chunks are never fetched.
        hits = self.store.search(principal, vector, limit=top_k * 2)
        if not hits:
            return RetrievalResult([])
        cleared, dropped = self._recheck(principal, hits)
        plausible = getattr(self.embedder, "plausible", None)
        if plausible is not None:  # relevance only - access was decided above
            cleared = [(h, t) for h, t in cleared if plausible(query, f"{t}\n{h.text}")]
        chunks = [
            ContextChunk(
                chunk_id=hit.chunk_id,
                doc_id=hit.doc_id,
                title=title,
                text=hit.text,
                score=hit.score,
                chunk_index=hit.chunk_index,
            )
            for hit, title in cleared
            if hit.score >= self.min_score
        ]
        return RetrievalResult(chunks[:top_k], dropped)

    def _recheck(self, principal: Principal, hits: list[Hit]) -> tuple[list[tuple[Hit, str]], int]:
        """Second gate, against the source of truth. It only ever removes hits:
        it catches access tags that are stale because a change has not
        propagated yet, chunks of deleted documents, and superseded content.
        Returns the surviving hits with their current titles, and the drop count.
        """
        with self.sessions() as session:
            rows = session.scalars(
                select(Document).where(
                    Document.tenant_id == principal.tenant_id,
                    Document.id.in_({hit.doc_id for hit in hits}),
                )
            )
            docs = {doc.id: doc for doc in rows}
        cleared: list[tuple[Hit, str]] = []
        for hit in hits:
            doc = docs.get(hit.doc_id)
            if (
                doc is not None
                and _can_read(doc, principal)
                and hit.content_version == doc.content_version
            ):
                cleared.append((hit, doc.title))
        return cleared, len(hits) - len(cleared)

    def ask(
        self,
        principal: Principal,
        question: str,
        *,
        top_k: int | None = None,
        request_id: str = "",
    ) -> AskResult:
        question = question.strip()[:MAX_QUESTION_CHARS]
        started = time.perf_counter()
        try:
            result = self.retrieve(principal, question, top_k)
            if result.chunks:
                answer = self.answerer.answer(question, result.chunks)
            else:
                # Same words whether the answer exists somewhere the caller
                # cannot see or nowhere at all.
                answer = Answer(NO_ANSWER, answerer=self.answerer.name)
        except Exception as exc:
            self.audit.record(
                action="ask",
                outcome="error",
                principal=principal,
                request_id=request_id,
                query=question,
                detail={"error": type(exc).__name__},
                latency_ms=(time.perf_counter() - started) * 1000,
            )
            raise

        by_id = {chunk.chunk_id: chunk for chunk in result.chunks}
        # An answerer can only cite what it was handed.
        used = [by_id[cid] for cid in answer.used_chunk_ids if cid in by_id]
        # If this write fails the request fails: no answer leaves without a record.
        self.audit.record(
            action="ask",
            outcome="answered" if result.chunks else "no_results",
            principal=principal,
            request_id=request_id,
            query=question,
            retrieved=[
                {"doc_id": c.doc_id, "chunk_index": c.chunk_index, "score": round(c.score, 4)}
                for c in result.chunks
            ],
            used_doc_ids=list(dict.fromkeys(c.doc_id for c in used)),
            detail={
                "answerer": answer.answerer,
                "dropped_stale": result.dropped_stale,
                "warnings": answer.warnings,
            },
            latency_ms=(time.perf_counter() - started) * 1000,
        )
        return AskResult(
            answer=answer.text,
            citations=[
                Citation(c.doc_id, c.title, c.chunk_index, round(c.score, 4), c.text[:240])
                for c in used
            ],
            answerer=answer.answerer,
            request_id=request_id,
            warnings=answer.warnings,
        )
