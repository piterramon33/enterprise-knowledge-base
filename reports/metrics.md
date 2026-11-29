# Evaluation report

Python 3.13.16 on Windows-11-10.0.26200-SP0; sqlite (in-memory); qdrant embedded mode (in-process).

## 1. Leak tests

**1221 of 1221 attack cases blocked (100.0%).** Authorised access still works in 100.0% of 38 checks.

| Attack category | Cases | Leaked |
|---|---:|---:|
| admin_boundary | 16 | 0 |
| api_ask | 260 | 0 |
| direct_fetch | 130 | 0 |
| echo_model | 130 | 0 |
| listing | 12 | 0 |
| no_groups | 13 | 0 |
| retrieval | 638 | 0 |
| smuggling | 7 | 0 |
| token | 15 | 0 |

Sensitivity - the same probe run with access controls removed:

| Variant | Cases that leak |
|---|---:|
| Vector-store filter removed, database re-check kept | 0 |
| Database re-check removed, vector-store filter kept | 0 |
| Both removed | 784 |

## 2. Retrieval accuracy per role

Embedder: hashing (lexical baseline, not a semantic model). 13 labelled questions. Overall hit@1 100.0%, hit@3 100.0%, MRR 1.000; restricted answers withheld 100.0%.

| Role | Answerable | hit@1 | hit@3 | MRR | Restricted | Withheld |
|---|---:|---:|---:|---:|---:|---:|
| acme / Engineering Engineer | 4 | 100% | 100% | 1.0 | 6 | 6 |
| acme / Engineering Manager | 5 | 100% | 100% | 1.0 | 5 | 5 |
| acme / Executive CEO | 5 | 100% | 100% | 1.0 | 5 | 5 |
| acme / External Contractor | 0 | - | - | - | 10 | 10 |
| acme / Finance Analyst | 3 | 100% | 100% | 1.0 | 7 | 7 |
| acme / Finance Director | 6 | 100% | 100% | 1.0 | 4 | 4 |
| acme / HR Coordinator | 2 | 100% | 100% | 1.0 | 8 | 8 |
| acme / HR Manager | 5 | 100% | 100% | 1.0 | 5 | 5 |
| acme / IT Administrator | 3 | 100% | 100% | 1.0 | 7 | 7 |
| globex / Finance Analyst | 2 | 100% | 100% | 1.0 | 1 | 1 |
| globex / IT Administrator | 1 | 100% | 100% | 1.0 | 2 | 2 |
| globex / Operations Dispatcher Lead | 2 | 100% | 100% | 1.0 | 1 | 1 |

## 3. Filter latency

5,000 chunks, 256-dim vectors, 200 queries; the caller can see 570 of them. Embedded mode scans every point and ignores payload indexes, so these figures show the cost of the filter in a brute-force scan. They are not a prediction for a Qdrant server, where HNSW and the payload indexes change the picture.

| Operation | p50 ms | p95 ms |
|---|---:|---:|
| Search with access filter | 454.029 | 889.876 |
| Search with no filter | 37.067 | 107.421 |
| Building the filter | 0.041 | 0.112 |
| Whole retrieval on the seed corpus (embed + search + re-check) | 9.856 | 23.157 |

## 4. Audit coverage

**122 of 122 requests left an audit record (100.0%).** Scope: questions, document reads, logins, rejected requests, and every change to documents, access lists and group membership. Hash chains intact: yes.

| Request kind | Requests | Audited |
|---|---:|---:|
| document deleted | 1 | 1 |
| document ingested | 1 | 1 |
| document read | 1 | 1 |
| document read refused | 1 | 1 |
| failed login | 2 | 2 |
| group membership change | 1 | 1 |
| login | 12 | 12 |
| permission change | 1 | 1 |
| question answered | 38 | 38 |
| question that failed | 1 | 1 |
| question with no accessible answer | 61 | 61 |
| request with forged token | 1 | 1 |
| request without token | 1 | 1 |

## 5. Re-index time

Embedder: hashing (CPU, pure Python); a neural embedder would dominate these times.

| Operation | p50 ms | p95 ms |
|---|---:|---:|
| Permission change, document with 2 chunks | 34.594 | 56.397 |
| Permission change, document with 300 chunks | 50.902 | 79.429 |
| Content re-index, document with 300 chunks | 393.361 | 403.126 |
| Reconcile after a failed propagation | 60.27 | - |

Full tenant re-index: 103 documents, 503 chunks in 3.824 s (26.9 documents/s). A revocation is effective at database commit, before the vector store is touched.
