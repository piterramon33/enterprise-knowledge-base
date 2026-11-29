"""Measure the five numbers the project is judged on.

    leak test pass rate | retrieval accuracy per role | filter latency
    audit coverage      | re-index time

Everything runs against throwaway in-memory stores unless ENTKB_QDRANT_URL is
set, in which case the latency benchmark uses that server.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import select

from .api import create_app
from .config import Settings
from .db import Document, User
from .generation import ExtractiveAnswerer
from .leakcheck import mutated, run_leak_probe
from .seed import load_seed, seed
from .security import Principal
from .service import KnowledgeBase
from .vectorstore import AccessFilteredStore, build_access_filter, collection_for

_EVAL_SECRET = "evaluation-run-signing-key-" + os.urandom(24).hex()


def fresh_kb() -> KnowledgeBase:
    settings = Settings(jwt_secret=_EVAL_SECRET, database_url="sqlite://", answerer="extractive")
    kb = KnowledgeBase.build(settings, answerer=ExtractiveAnswerer())
    seed(kb)
    return kb


def _percentiles(samples_ms: list[float]) -> dict[str, float]:
    ordered = sorted(samples_ms)
    pick = lambda q: ordered[min(len(ordered) - 1, int(q * len(ordered)))]  # noqa: E731
    return {
        "p50_ms": round(pick(0.50), 3),
        "p95_ms": round(pick(0.95), 3),
        "mean_ms": round(statistics.fmean(ordered), 3),
    }


def _timed(fn, repeat: int) -> list[float]:
    samples = []
    for _ in range(repeat):
        started = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - started) * 1000)
    return samples


def _id(kb: KnowledgeBase, tenant: str, key: str) -> str:
    with kb.sessions() as session:
        return session.scalar(
            select(Document.id).where(Document.tenant_id == tenant, Document.doc_key == key)
        )


# -- 1. leak tests ----------------------------------------------------------


def measure_leaks(data: dict[str, Any]) -> dict[str, Any]:
    kb = fresh_kb()
    report = run_leak_probe(kb, data)
    kb.close()

    out: dict[str, Any] = {
        "cases": report.total,
        "passed": report.total - len(report.failures),
        "pass_rate": round(report.pass_rate, 4),
        "by_category": report.by_category(),
        "failures": [f"{c.category}: {c.name} - {c.detail}" for c in report.failures[:20]],
        "authorized_access_rate": round(report.access_rate, 4),
        "authorized_access_checks": report.access_checks,
        "sensitivity": {},
    }
    # How many cases fail when the controls are removed. Each variant gets its
    # own data: a leaky run contaminates the audit log.
    for label, flags in {
        "filter_removed": (True, False),
        "recheck_removed": (False, True),
        "both_removed": (True, True),
    }.items():
        kb = fresh_kb()
        broken = run_leak_probe(mutated(kb, filter_off=flags[0], recheck_off=flags[1]), data)
        out["sensitivity"][label] = len(broken.failures)
        kb.close()
    return out


# -- 2. retrieval accuracy per role -----------------------------------------


def measure_retrieval(data: dict[str, Any]) -> dict[str, Any]:
    kb = fresh_kb()
    roles: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    with kb.sessions() as session:
        ids = {(d.tenant_id, d.doc_key): d.id for d in session.scalars(select(Document))}
        user_ids = {u.email: u.id for u in session.scalars(select(User))}
    for tenant in data["tenants"]:
        visible = {d["key"]: set(d["visible_to"]) for d in tenant["documents"]}
        questions = [q for q in data["questions"] if q["tenant"] == tenant["id"]]
        for user in tenant["users"]:
            role = f'{tenant["id"]} / {user["department"]} {user["role"]}'
            principal = Principal(
                user_ids[user["email"]], tenant["id"], user["email"], frozenset(user["groups"])
            )
            stats = roles[role]
            for item in questions:
                expected = ids[(tenant["id"], item["doc"])]
                chunks = kb.retrieve(principal, item["question"], 5).chunks
                ranked = list(dict.fromkeys(c.doc_id for c in chunks))
                if user["email"] in visible[item["doc"]]:
                    stats["answerable"] += 1
                    stats["hit_at_1"] += ranked[:1] == [expected]
                    stats["hit_at_3"] += expected in ranked[:3]
                    stats["mrr"] += 1 / (ranked.index(expected) + 1) if expected in ranked else 0
                else:
                    stats["restricted"] += 1
                    stats["correctly_withheld"] += expected not in ranked
    kb.close()

    per_role = {}
    totals: dict[str, float] = defaultdict(float)
    for role, s in sorted(roles.items()):
        for key, value in s.items():
            totals[key] += value
        answerable = s["answerable"]
        per_role[role] = {
            "answerable_questions": int(answerable),
            "hit_at_1": round(s["hit_at_1"] / answerable, 3) if answerable else None,
            "hit_at_3": round(s["hit_at_3"] / answerable, 3) if answerable else None,
            "mrr": round(s["mrr"] / answerable, 3) if answerable else None,
            "restricted_questions": int(s["restricted"]),
            "correctly_withheld": int(s["correctly_withheld"]),
        }
    return {
        "embedder": "hashing (lexical baseline, not a semantic model)",
        "questions": len(data["questions"]),
        "overall": {
            "hit_at_1": round(totals["hit_at_1"] / totals["answerable"], 3),
            "hit_at_3": round(totals["hit_at_3"] / totals["answerable"], 3),
            "mrr": round(totals["mrr"] / totals["answerable"], 3),
            "withheld_rate": round(totals["correctly_withheld"] / totals["restricted"], 3),
        },
        "per_role": per_role,
    }


# -- 3. filter latency ------------------------------------------------------


def measure_latency(data: dict[str, Any], chunks: int = 5000, queries: int = 200) -> dict[str, Any]:
    dim, n_groups, per_doc = 256, 50, 10
    rng = np.random.default_rng(7)
    url = os.environ.get("ENTKB_QDRANT_URL")
    client = QdrantClient(url=url) if url else QdrantClient(":memory:")
    store = AccessFilteredStore(client, dim, remote=bool(url))
    tenant = "latency-bench"
    name = collection_for(tenant)
    if client.collection_exists(name):
        client.delete_collection(name)

    groups = [f"group-{i:02d}" for i in range(n_groups)]
    for doc in range(chunks // per_doc):
        vectors = rng.standard_normal((per_doc, dim)).astype("float32")
        allowed = rng.choice(groups, size=int(rng.integers(1, 4)), replace=False)
        store.upsert_chunks(
            tenant_id=tenant,
            doc_id=f"doc-{doc}",
            title=f"Document {doc}",
            allowed_groups=[str(g) for g in allowed],
            acl_version=1,
            content_version=1,
            chunks=[f"chunk {i} of document {doc}" for i in range(per_doc)],
            vectors=vectors.tolist(),
        )

    principal = Principal("bench", tenant, "bench@example", frozenset(groups[:3]))
    probes = rng.standard_normal((queries, dim)).astype("float32").tolist()
    it = iter(probes)
    filtered = _timed(lambda: store.search(principal, next(it), 10), queries)
    it = iter(probes)
    unfiltered = _timed(lambda: client.query_points(name, query=next(it), limit=10), queries)
    build = _timed(lambda: build_access_filter(principal), 2000)
    matching = client.count(name, count_filter=build_access_filter(principal), exact=True).count
    client.delete_collection(name)
    client.close()

    kb = fresh_kb()
    with kb.sessions() as session:
        user = session.scalar(select(User).where(User.email == "frank@acme.example"))
    frank = Principal(user.id, "acme", user.email, frozenset(user.groups))
    questions = [q["question"] for q in data["questions"]] * 20
    it = iter(questions)
    end_to_end = _timed(lambda: kb.retrieve(frank, next(it), 5), len(questions))
    kb.close()

    f, u = _percentiles(filtered), _percentiles(unfiltered)
    return {
        "backend": f"qdrant server at {url}" if url else "qdrant embedded mode (in-process)",
        "note": (
            "Measured against a Qdrant server with keyword payload indexes."
            if url else
            "Embedded mode scans every point and ignores payload indexes, so these figures "
            "show the cost of the filter in a brute-force scan. They are not a prediction "
            "for a Qdrant server, where HNSW and the payload indexes change the picture."
        ),
        "chunks": chunks,
        "vector_dim": dim,
        "queries": queries,
        "chunks_visible_to_caller": matching,
        "filtered_search": f,
        "unfiltered_search": u,
        "filter_overhead_p50_ms": round(f["p50_ms"] - u["p50_ms"], 3),
        "filter_construction": _percentiles(build),
        "end_to_end_retrieval_seed_corpus": {
            **_percentiles(end_to_end),
            "includes": "query embedding, filtered search, database re-check",
        },
    }


# -- 4. audit coverage ------------------------------------------------------


class _BrokenAnswerer:
    name = "broken"

    def answer(self, question, chunks):
        raise RuntimeError("simulated model failure")


def measure_audit(data: dict[str, Any]) -> dict[str, Any]:
    kb = fresh_kb()
    password = data["demo_password"]
    kinds: dict[str, list[str]] = defaultdict(list)

    with TestClient(create_app(kb), raise_server_exceptions=False) as client:

        def login(email: str, pw: str = password):
            return client.post("/auth/token", data={"username": email, "password": pw})

        def note(kind: str, response) -> None:
            kinds[kind].append(response.headers["x-request-id"])

        def bearer(response) -> dict[str, str]:
            return {"Authorization": f'Bearer {response.json()["access_token"]}'}

        tokens = {}
        for tenant in data["tenants"]:
            for user in tenant["users"]:
                response = login(user["email"])
                note("login", response)
                tokens[user["email"]] = bearer(response)
        note("failed login", login("alice@acme.example", "wrong"))
        note("failed login", login("nobody@nowhere.example", "wrong"))

        for tenant in data["tenants"]:
            for user in tenant["users"]:
                for item in (q for q in data["questions"] if q["tenant"] == tenant["id"]):
                    response = client.post(
                        "/ask", json={"question": item["question"]}, headers=tokens[user["email"]]
                    )
                    cited = bool(response.json().get("citations"))
                    note("question answered" if cited else "question with no accessible answer",
                         response)

        note("request without token", client.post("/ask", json={"question": "x"}))
        note("request with forged token",
             client.post("/ask", json={"question": "x"}, headers={"Authorization": "Bearer forged"}))

        admin = tokens["ivan@acme.example"]
        docs = client.get("/documents", params={"all": "true"}, headers=admin).json()
        users = client.get("/users", headers=admin).json()
        handbook = next(d for d in docs if d["doc_key"] == "employee-handbook")
        other = next(d for d in docs if d["doc_key"] == "expense-policy")
        target_user = next(u for u in users if u["email"] == "henry@acme.example")
        note("document read", client.get(f'/documents/{handbook["id"]}', headers=admin))
        note("document read refused",
             client.get(f'/documents/{handbook["id"]}', headers=tokens["nora@acme.example"]))
        note("permission change", client.put(
            f'/documents/{handbook["id"]}/acl', json={"allowed_groups": ["executives"]}, headers=admin))
        note("document ingested", client.post("/documents", headers=admin, json={
            "doc_key": "eval-doc", "title": "Eval", "content": "Evaluation document.",
            "allowed_groups": ["it"]}))
        note("document deleted", client.delete(f'/documents/{other["id"]}', headers=admin))
        note("group membership change", client.put(
            f'/users/{target_user["id"]}/groups', json={"groups": ["all-staff"]}, headers=admin))

        kb.answerer = _BrokenAnswerer()
        logging.disable(logging.CRITICAL)  # the simulated failure would print a traceback
        try:
            note("question that failed",
                 client.post("/ask", json={"question": "on-call engineer"}, headers=admin))
        finally:
            logging.disable(logging.NOTSET)

    total = covered = 0
    breakdown = {}
    for kind, request_ids in sorted(kinds.items()):
        hit = sum(1 for rid in request_ids if kb.audit.by_request(rid))
        breakdown[kind] = {"requests": len(request_ids), "audited": hit}
        total += len(request_ids)
        covered += hit
    chains = {c: vars(kb.audit.verify(c)) for c in ("acme", "globex", "_system")}
    kb.close()
    return {
        "requests": total,
        "audited": covered,
        "coverage": round(covered / total, 4),
        "scope": "questions, document reads, logins, rejected requests, and every change to "
                 "documents, access lists and group membership",
        "by_kind": breakdown,
        "hash_chains_intact": all(c["ok"] for c in chains.values()),
        "chain_lengths": {name: c["checked"] for name, c in chains.items()},
    }


# -- 5. re-index time -------------------------------------------------------


def measure_reindex(data: dict[str, Any]) -> dict[str, Any]:
    kb = fresh_kb()
    with kb.sessions() as session:
        admin_row = session.scalar(select(User).where(User.email == "ivan@acme.example"))
    admin = Principal(admin_row.id, "acme", admin_row.email, frozenset(admin_row.groups), True)

    paragraph = "Section {i}. " + "The quarterly logistics review covers routing, staffing and cost. " * 4
    big = kb.ingest_document(
        tenant_id="acme", doc_key="large-report", title="Large Report",
        content="\n\n".join(paragraph.format(i=i) for i in range(300)),
        allowed_groups=["finance"],
    )
    toggles = iter([["executives"], ["finance"]] * 5)
    acl_big = _timed(lambda: kb.set_document_acl(admin, big.id, next(toggles)), 10)

    small_id = _id(kb, "acme", "salary-bands-2026")
    small_chunks = kb.store.count_chunks("acme", small_id)
    toggles = iter([["executives"], ["finance-leads", "hr-managers"]] * 10)
    acl_small = _timed(lambda: kb.set_document_acl(admin, small_id, next(toggles)), 20)

    big_again = _timed(lambda: kb._sync_document(big.id), 3)  # noqa: SLF001

    for i in range(100):
        kb.ingest_document(
            tenant_id="globex", doc_key=f"bulk-{i}", title=f"Bulk document {i}",
            content="\n\n".join(paragraph.format(i=j) for j in range(5)),
            allowed_groups=["operations"],
        )
    total_chunks = kb.store.count_chunks("globex")
    started = time.perf_counter()
    count = kb.reindex("globex")
    full_seconds = time.perf_counter() - started

    # recovery after a failed propagation
    def unavailable(*args, **kwargs):
        raise ConnectionError("vector store unreachable")

    original = kb.store.set_document_acl
    kb.store.set_document_acl = unavailable
    try:
        kb.set_document_acl(admin, small_id, ["executives"])
    except ConnectionError:
        pass
    finally:
        kb.store.set_document_acl = original
    reconcile = _timed(lambda: kb.reconcile("acme"), 1)
    kb.close()

    return {
        "permission_change": {
            "what": "rewrite access tags on a document's chunks (no re-embedding)",
            f"document_with_{small_chunks}_chunks": _percentiles(acl_small),
            f"document_with_{big.chunk_count}_chunks": _percentiles(acl_big),
            "revocation_effective": "at database commit, before the vector store is touched",
        },
        "content_reindex": {
            "what": "re-chunk, re-embed and replace",
            f"document_with_{big.chunk_count}_chunks": _percentiles(big_again),
            "full_tenant": {
                "documents": count,
                "chunks": total_chunks,
                "seconds": round(full_seconds, 3),
                "documents_per_second": round(count / full_seconds, 1),
                "chunks_per_second": round(total_chunks / full_seconds, 1),
            },
        },
        "reconcile_after_failed_propagation_ms": round(reconcile[0], 3),
        "embedder": "hashing (CPU, pure Python); a neural embedder would dominate these times",
    }


# -- report -----------------------------------------------------------------


def run(chunks: int = 5000) -> dict[str, Any]:
    data = load_seed()
    return {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "database": "sqlite (in-memory)",
        },
        "leak_tests": measure_leaks(data),
        "retrieval_accuracy": measure_retrieval(data),
        "filter_latency": measure_latency(data, chunks=chunks),
        "audit_coverage": measure_audit(data),
        "reindex_time": measure_reindex(data),
    }


def render(m: dict[str, Any]) -> str:
    leak, acc, lat, aud, rex = (
        m["leak_tests"], m["retrieval_accuracy"], m["filter_latency"],
        m["audit_coverage"], m["reindex_time"],
    )
    pct = lambda v: "-" if v is None else f"{v:.0%}"  # noqa: E731
    lines = [
        "# Evaluation report",
        "",
        f'Python {m["environment"]["python"]} on {m["environment"]["platform"]}; '
        f'{m["environment"]["database"]}; {lat["backend"]}.',
        "",
        "## 1. Leak tests",
        "",
        f'**{leak["passed"]} of {leak["cases"]} attack cases blocked '
        f'({leak["pass_rate"]:.1%}).** Authorised access still works in '
        f'{leak["authorized_access_rate"]:.1%} of {leak["authorized_access_checks"]} checks.',
        "",
        "| Attack category | Cases | Leaked |",
        "|---|---:|---:|",
        *[f'| {cat} | {v["cases"]} | {v["failed"]} |' for cat, v in leak["by_category"].items()],
        "",
        "Sensitivity - the same probe run with access controls removed:",
        "",
        "| Variant | Cases that leak |",
        "|---|---:|",
        f'| Vector-store filter removed, database re-check kept | {leak["sensitivity"]["filter_removed"]} |',
        f'| Database re-check removed, vector-store filter kept | {leak["sensitivity"]["recheck_removed"]} |',
        f'| Both removed | {leak["sensitivity"]["both_removed"]} |',
        "",
        "## 2. Retrieval accuracy per role",
        "",
        f'Embedder: {acc["embedder"]}. {acc["questions"]} labelled questions. Overall hit@1 '
        f'{acc["overall"]["hit_at_1"]:.1%}, hit@3 {acc["overall"]["hit_at_3"]:.1%}, '
        f'MRR {acc["overall"]["mrr"]:.3f}; restricted answers withheld '
        f'{acc["overall"]["withheld_rate"]:.1%}.',
        "",
        "| Role | Answerable | hit@1 | hit@3 | MRR | Restricted | Withheld |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for role, r in acc["per_role"].items():
        lines.append(
            f'| {role} | {r["answerable_questions"]} | {pct(r["hit_at_1"])} | {pct(r["hit_at_3"])} '
            f'| {"-" if r["mrr"] is None else r["mrr"]} | {r["restricted_questions"]} '
            f'| {r["correctly_withheld"]} |'
        )
    e2e = lat["end_to_end_retrieval_seed_corpus"]
    lines += [
        "",
        "## 3. Filter latency",
        "",
        f'{lat["chunks"]:,} chunks, {lat["vector_dim"]}-dim vectors, {lat["queries"]} queries; '
        f'the caller can see {lat["chunks_visible_to_caller"]:,} of them. {lat["note"]}',
        "",
        "| Operation | p50 ms | p95 ms |",
        "|---|---:|---:|",
        f'| Search with access filter | {lat["filtered_search"]["p50_ms"]} | {lat["filtered_search"]["p95_ms"]} |',
        f'| Search with no filter | {lat["unfiltered_search"]["p50_ms"]} | {lat["unfiltered_search"]["p95_ms"]} |',
        f'| Building the filter | {lat["filter_construction"]["p50_ms"]} | {lat["filter_construction"]["p95_ms"]} |',
        f'| Whole retrieval on the seed corpus (embed + search + re-check) | {e2e["p50_ms"]} | {e2e["p95_ms"]} |',
        "",
        "## 4. Audit coverage",
        "",
        f'**{aud["audited"]} of {aud["requests"]} requests left an audit record '
        f'({aud["coverage"]:.1%}).** Scope: {aud["scope"]}. Hash chains intact: '
        f'{"yes" if aud["hash_chains_intact"] else "NO"}.',
        "",
        "| Request kind | Requests | Audited |",
        "|---|---:|---:|",
        *[f'| {kind} | {v["requests"]} | {v["audited"]} |' for kind, v in aud["by_kind"].items()],
        "",
        "## 5. Re-index time",
        "",
        f'Embedder: {rex["embedder"]}.',
        "",
        "| Operation | p50 ms | p95 ms |",
        "|---|---:|---:|",
    ]
    for section, label in (("permission_change", "Permission change"),
                           ("content_reindex", "Content re-index")):
        for key, value in rex[section].items():
            if key.startswith("document_with_"):
                size = key.removeprefix("document_with_").replace("_", " ")
                lines.append(f'| {label}, document with {size} | {value["p50_ms"]} | {value["p95_ms"]} |')
    full = rex["content_reindex"]["full_tenant"]
    lines += [
        f'| Reconcile after a failed propagation | {rex["reconcile_after_failed_propagation_ms"]} | - |',
        "",
        f'Full tenant re-index: {full["documents"]} documents, {full["chunks"]} chunks in '
        f'{full["seconds"]} s ({full["documents_per_second"]} documents/s). '
        f'A revocation is effective {rex["permission_change"]["revocation_effective"]}.',
        "",
    ]
    return "\n".join(lines)


def main(out_dir: str = "reports", chunks: int = 5000) -> dict[str, Any]:
    metrics = run(chunks=chunks)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    report = render(metrics)
    (out / "metrics.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Written to {out / 'metrics.md'} and {out / 'metrics.json'}")
    return metrics
