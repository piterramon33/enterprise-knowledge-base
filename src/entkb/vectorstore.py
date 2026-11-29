"""Vector store with the access filter built in.

This module is the choke point. `AccessFilteredStore.search` is the only way to
read chunks, it takes a `Principal` rather than a filter, and the filter is
derived here from that principal alone. There is no unfiltered search method to
call by mistake.

Two independent conditions keep data apart:

* tenant - each tenant has its own collection, chosen from the principal, and
  every point also carries `tenant_id`, which the filter requires as well;
* groups - a chunk is returned only if its `allowed_groups` shares at least one
  entry with the principal's groups.
"""

from __future__ import annotations

import re
import threading
import uuid
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from .config import Settings
from .security import Principal

_TENANT_SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
_POINT_NAMESPACE = uuid.UUID("6f1d1c5e-6f0b-4f0e-9d59-0d5b6a8a2b11")


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    doc_id: str
    chunk_index: int
    title: str
    text: str
    score: float
    acl_version: int
    content_version: int


def validate_tenant_id(tenant_id: str) -> str:
    if not isinstance(tenant_id, str) or not _TENANT_SLUG.match(tenant_id):
        raise ValueError(f"invalid tenant id: {tenant_id!r}")
    return tenant_id


def collection_for(tenant_id: str) -> str:
    return f"kb_{validate_tenant_id(tenant_id)}"


def build_access_filter(principal: Principal) -> models.Filter | None:
    """The filter every search runs under, or None when nothing may be returned.

    None is returned for a principal with no groups instead of an "any of []"
    condition: what an empty match list means is an engine detail, and a
    permission check must not depend on it.
    """
    groups = sorted(g for g in principal.groups if isinstance(g, str) and g)
    if not groups:
        return None
    return models.Filter(
        must=[
            models.FieldCondition(
                key="tenant_id", match=models.MatchValue(value=validate_tenant_id(principal.tenant_id))
            ),
            models.FieldCondition(key="allowed_groups", match=models.MatchAny(any=groups)),
        ]
    )


def _doc_filter(tenant_id: str, doc_id: str) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id)),
            models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
        ]
    )


class AccessFilteredStore:
    def __init__(self, client: QdrantClient, dim: int, *, remote: bool = False) -> None:
        self._client = client
        self._dim = dim
        self._remote = remote
        # Qdrant's embedded (local) mode is not safe for concurrent use, and the
        # API serves requests from a thread pool.
        self._lock = threading.RLock()
        self._known: set[str] = set()

    @classmethod
    def from_settings(cls, settings: Settings, dim: int) -> "AccessFilteredStore":
        if settings.qdrant_url:
            client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
            return cls(client, dim, remote=True)
        if settings.qdrant_path:
            return cls(QdrantClient(path=settings.qdrant_path), dim)
        return cls(QdrantClient(":memory:"), dim)

    def close(self) -> None:
        with self._lock:
            self._client.close()

    # -- writes (called by the ingestion service only) ---------------------

    def ensure_tenant(self, tenant_id: str) -> str:
        name = collection_for(tenant_id)
        with self._lock:
            if name in self._known:
                return name
            if not self._client.collection_exists(name):
                self._client.create_collection(
                    name,
                    vectors_config=models.VectorParams(
                        size=self._dim, distance=models.Distance.COSINE
                    ),
                )
                if self._remote:
                    # Embedded mode scans payloads directly and ignores indexes.
                    self._client.create_payload_index(
                        name,
                        field_name="tenant_id",
                        field_schema=models.KeywordIndexParams(type="keyword", is_tenant=True),
                    )
                    for field in ("allowed_groups", "doc_id"):
                        self._client.create_payload_index(
                            name, field_name=field, field_schema=models.PayloadSchemaType.KEYWORD
                        )
            self._known.add(name)
        return name

    def upsert_chunks(
        self,
        *,
        tenant_id: str,
        doc_id: str,
        title: str,
        allowed_groups: list[str],
        acl_version: int,
        content_version: int,
        chunks: list[str],
        vectors: list[list[float]],
    ) -> None:
        name = self.ensure_tenant(tenant_id)
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(_POINT_NAMESPACE, f"{doc_id}:{content_version}:{index}")),
                vector=vector,
                payload={
                    "tenant_id": tenant_id,
                    "doc_id": doc_id,
                    "chunk_index": index,
                    "title": title,
                    "text": text,
                    "allowed_groups": sorted(allowed_groups),
                    "acl_version": acl_version,
                    "content_version": content_version,
                },
            )
            for index, (text, vector) in enumerate(zip(chunks, vectors, strict=True))
        ]
        if not points:
            return
        with self._lock:
            for start in range(0, len(points), 256):
                self._client.upsert(name, points=points[start : start + 256], wait=True)

    def delete_other_versions(self, tenant_id: str, doc_id: str, keep_content_version: int) -> None:
        """Remove chunks left over from earlier content, so nothing is orphaned."""
        name = self.ensure_tenant(tenant_id)
        flt = _doc_filter(tenant_id, doc_id)
        flt.must_not = [
            models.FieldCondition(
                key="content_version", match=models.MatchValue(value=keep_content_version)
            )
        ]
        with self._lock:
            self._client.delete(name, points_selector=models.FilterSelector(filter=flt), wait=True)

    def set_document_acl(
        self, tenant_id: str, doc_id: str, allowed_groups: list[str], acl_version: int
    ) -> None:
        """Rewrite the access tags on every chunk of a document. No re-embedding."""
        name = self.ensure_tenant(tenant_id)
        with self._lock:
            self._client.set_payload(
                name,
                payload={"allowed_groups": sorted(allowed_groups), "acl_version": acl_version},
                points=_doc_filter(tenant_id, doc_id),
                wait=True,
            )

    def delete_document(self, tenant_id: str, doc_id: str) -> None:
        name = self.ensure_tenant(tenant_id)
        with self._lock:
            self._client.delete(
                name,
                points_selector=models.FilterSelector(filter=_doc_filter(tenant_id, doc_id)),
                wait=True,
            )

    def count_chunks(self, tenant_id: str, doc_id: str | None = None) -> int:
        name = self.ensure_tenant(tenant_id)
        flt = _doc_filter(tenant_id, doc_id) if doc_id else None
        with self._lock:
            return self._client.count(name, count_filter=flt, exact=True).count

    # -- the one read path -------------------------------------------------

    def search(self, principal: Principal, vector: list[float], limit: int) -> list[Hit]:
        flt = build_access_filter(principal)
        if flt is None or limit <= 0:
            return []
        name = self.ensure_tenant(principal.tenant_id)
        with self._lock:
            response = self._client.query_points(
                name, query=vector, query_filter=flt, limit=limit, with_payload=True
            )
        hits: list[Hit] = []
        for point in response.points:
            payload = point.payload or {}
            hits.append(
                Hit(
                    chunk_id=str(point.id),
                    doc_id=payload.get("doc_id", ""),
                    chunk_index=int(payload.get("chunk_index", 0)),
                    title=payload.get("title", ""),
                    text=payload.get("text", ""),
                    score=float(point.score),
                    acl_version=int(payload.get("acl_version", 0)),
                    content_version=int(payload.get("content_version", 0)),
                )
            )
        return hits
