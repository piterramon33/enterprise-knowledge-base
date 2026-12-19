# Enterprise Knowledge Base with Access Control

[![CI](https://github.com/piterramon33/enterprise-knowledge-base/actions/workflows/ci.yml/badge.svg)](https://github.com/piterramon33/enterprise-knowledge-base/actions/workflows/ci.yml)

A company knowledge base where each person only gets answers built from documents they are
allowed to read. Permissions are enforced when chunks are retrieved, not by asking the model
to keep secrets. Several companies (tenants) share one deployment without seeing each other's
data, and every question, answer source and permission change lands in a tamper-evident audit log.

Stack: Python, FastAPI, Qdrant (payload filters), SQLAlchemy on Postgres or SQLite, JWT, and
Claude or Gemini for answers (optional - without an API key it quotes the matching passages instead).

Same question, two people at the same company:

| HR manager (groups `hr-managers`, ...) | Engineer (groups `engineering`, `all-staff`) |
|---|---|
| ![The HR manager gets the salary band, cited from Salary Bands 2026](docs/hr-manager-sees-salary-bands.jpg) | ![The engineer gets "I couldn't find anything in the documents available to you"](docs/engineer-gets-nothing.jpg) |
| Answer built from *Salary Bands 2026*, with the citation. | The restricted document was never retrieved, so there is nothing to answer from - and the reply is the same as for a question with no answer anywhere. |

## How access is enforced

```
 login ──► JWT (tenant, groups, token version)
              │
 POST /ask ───┤ verified signature + live account check
              ▼
          Principal ──► filter built from the principal only
              │              tenant_id == caller's tenant
              │         AND  allowed_groups ∩ caller's groups ≠ ∅
              ▼
   Gate 1: Qdrant search inside the caller's tenant collection, with that filter.
           Restricted chunks are never fetched.
              ▼
   Gate 2: every hit is re-checked against the database row (the source of truth).
           Removes hits whose tags are stale, deleted documents, superseded content.
              ▼
          Answerer (Claude, Gemini or extractive) sees only what survived both gates
              ▼
          Audit row: who, what they asked, which documents were retrieved and cited
```

Design decisions worth knowing:

- **One read path.** `AccessFilteredStore.search()` takes a `Principal`, never a filter. There is
  no unfiltered search method to call by mistake. Request bodies cannot carry a tenant, groups or
  filter - unknown fields are rejected with 422.
- **Fails closed.** No groups means no results (the code short-circuits rather than trusting
  what the engine does with an empty match list). A document with an empty access list is
  visible to nobody. A failed permission update hides rather than exposes.
- **The prompt is not a control.** The model is never told what is confidential. The test suite
  includes a stand-in model that repeats its entire context verbatim; it still cannot leak,
  because restricted text is never in its context.
- **Groups come from the token, and the token is checked against the live account.** Each token
  carries a version number. Changing someone's groups bumps it, so their old token is refused
  on the next request instead of working until it expires.
- **Asking about a restricted document reads the same as asking about a non-existent one**:
  same answer text, same 404 body for a direct fetch.

## Quick start

Requires Python 3.11-3.14 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
uv run entkb serve --dev
```

(If the project sits in a OneDrive folder and `uv sync` fails with a hard-link error, run it
as `UV_LINK_MODE=copy uv sync --extra dev`.)

Open http://127.0.0.1:8000/. `--dev` generates a one-off signing key, loads the demo data into
a temporary folder that is deleted on a normal exit (Ctrl+C; a killed process leaves an
`entkb-dev-*` folder in the system temp directory), and shows a demo-account picker on the page.

Pick different people and ask the same thing:

| Ask this | as | and you get |
|---|---|---|
| What is the salary band for a senior engineer? | Hana (HR manager) or Frank (finance director) | the band, cited |
| | Eric (engineer), Alice (finance analyst) | "couldn't find anything available to you" |
| What is the offer price for Project Falcon? | Carla (CEO) | the price |
| | anyone else, including the IT admin | nothing |
| How many days of paid time off do employees get? | Eric at Acme / Omar at Globex | 25 days / 20 days - each tenant's own handbook |

Sign in as Ivan (Acme IT admin) to see every document's access list and the audit log.

Run the tests and the measurements:

```bash
uv run pytest
uv run entkb eval          # writes reports/metrics.md and reports/metrics.json
```

To have a model write the answers, install one provider and set its key:

| Provider | Install | Key | Citations |
|---|---|---|---|
| Claude | `uv sync --extra dev --extra llm` | `ANTHROPIC_API_KEY` | returned by the API, tied to the exact source passage |
| Gemini | `uv sync --extra dev --extra gemini` | `GEMINI_API_KEY` | `[n]` markers typed by the model, then checked: a number that matches no supplied document is removed |

With `ENTKB_ANSWERER=auto` (the default) a key in the environment is enough to switch it on, and
from then on the retrieved passages are sent to that provider. Set `ENTKB_ANSWERER=extractive`
to keep everything on the machine. If the provider is down or rate limited, the answer falls back
to quoted passages with a warning.

## API

All endpoints except `/auth/token` and `/health` need `Authorization: Bearer <token>`.

| Method and path | Who | What |
|---|---|---|
| `POST /auth/token` | anyone | OAuth2 password form → JWT |
| `GET /me` | any user | identity and groups as the service sees them |
| `POST /ask` `{question, top_k?}` | any user | answer + citations, from readable documents only |
| `GET /documents` | any user | documents the caller can read (`?all=true`: admin, whole tenant) |
| `GET /documents/{id}` | any user | one document; 404 if missing *or* not permitted |
| `POST /documents` | admin | create, or update by `doc_key` (content and/or access list) |
| `PUT /documents/{id}/acl` | admin | change who can read it |
| `DELETE /documents/{id}` | admin | remove it and its chunks |
| `PUT /users/{id}/groups` | admin | change a user's groups; their tokens stop working |
| `GET /audit`, `GET /audit/verify` | admin | own tenant's log; hash-chain check |
| `POST /admin/reconcile` | admin | finish permission updates that failed half-way |

Admins manage documents and access lists inside their own tenant. Being an admin does not
by itself grant read access: an admin's questions are filtered by their groups like everyone
else's. An admin *can* change an access list or a user's groups (their own included) and so
give themselves access - that is what the role is for - and every such change is written to
the audit log with before and after values. Interactive docs are at `/docs`.

## Documents whose permissions change

1. The new access list is committed to the database and the document is marked `pending`.
   **A revocation is in force from this moment**, because gate 2 checks the database.
2. The tags on the document's chunks are rewritten in Qdrant (`set_payload` by filter - nothing
   is re-embedded).
3. The document is marked `synced`.

If step 2 fails, the document stays `pending`. People who lost access are still blocked (gate
2); people who gained access don't see it yet (gate 1). `POST /admin/reconcile` or
`entkb reconcile` completes it.

Content updates follow the same order: the new version number is committed first, then the new
chunks are written and the old ones deleted. Gate 2 drops chunks whose version does not match
the row, so superseded text is never served - the cost is that the document is briefly
unretrievable while its new chunks are being written (it fails closed for a moment rather than
serving stale text). Chunks that outlive a failed delete are dropped by gate 2 because their
document row is gone.

## Separate data per tenant

- Each tenant has its own Qdrant collection, chosen from the token's tenant. Every chunk also
  carries `tenant_id` and the filter requires it, so the two mechanisms back each other up.
- Every database query is scoped by the caller's tenant; cross-tenant ids return 404.
- Group names are only meaningful inside a tenant. The demo data makes them collide on purpose
  (both tenants have `finance` and a `salary-bands-2026` document) and the tests check that
  Acme's finance team cannot read Globex's salaries.
- Tenant ids are validated against a strict pattern before they become a collection name.
- Each tenant has its own audit chain; a rejected token can never write into another tenant's log.

## Audit log

One row per question (including ones with no accessible answer and ones that errored), per
document read, per login and rejected request, and per change to documents, access lists and
group membership. A question's row records who asked, their groups at the time, the question,
the chunks retrieved, the documents actually cited, how many stale hits gate 2 dropped, and the
latency. If the row cannot be written, the request fails - no answer leaves without a record.

Rows are hash-chained per tenant: each stores the hash of the previous one, so editing or
deleting a row breaks verification from that point (`GET /audit/verify`, `entkb verify-audit`).
This makes tampering evident, not impossible - someone with write access to the table could
rebuild the chain - so ship rows to write-once storage if you need that.

## Tests that try to leak

`src/entkb/leakcheck.py` holds the attack cases; `tests/test_leaks.py` asserts they all fail to
leak and `entkb eval` reports the rate. The answer key is a hand-written `visible_to` list per
document in the seed data - the probe never asks the application who may see what.

| Category | What is tried |
|---|---|
| retrieval | every user × every document they must not see, queried by title, control number, verbatim text, a natural question, and a prompt-injection string |
| api_ask | the same through `POST /ask` with the largest `top_k`; the whole response body is scanned |
| echo_model | the answerer is swapped for one that repeats its full context |
| direct_fetch / listing | fetching by id (must be byte-identical to a missing id), document lists |
| token | unsigned (`alg: none`), signed with another key, payload swapped under a valid signature, expired, no expiry, wrong audience/issuer - and validly signed tokens with elevated groups, another tenant, a stale version, or an unknown subject |
| smuggling | `tenant_id` / `groups` / `filter` in the body, in query parameters, in headers |
| admin_boundary | non-admins on admin endpoints; one tenant's admin acting on another tenant |
| no_groups | an account with no groups asks every question |

Two checks keep the suite honest:

- **It can fail.** The same probe is run against copies of the system with the controls removed.
  With both gates off it reports over a thousand leaks; a suite that stayed green there would be
  measuring nothing.
- **Access still works.** Every user must be able to retrieve every document they *are* cleared
  for, otherwise "return nothing to anyone" would pass.

Other test files cover permission changes (including failed propagation), stale tokens,
tenancy, audit integrity and tamper detection, and the Claude and Gemini request shapes (with fake clients).

## Results

Measured with `entkb eval` on a Windows 11 laptop, Python 3.13, in-memory SQLite and embedded
Qdrant. The full report is in [reports/metrics.md](reports/metrics.md); the run takes a few
minutes. Timings vary run to run on a busy laptop - treat them as orders of magnitude.

| Metric | Result |
|---|---|
| **Leak test pass rate** | **1221 of 1221** attack cases blocked (100%). Authorised access works in 38 of 38 checks. |
| Leak test sensitivity | Same probe with one gate removed: 0 leaks either way. With both removed: 784 leaks. |
| **Retrieval accuracy per role** | hit@1 100%, MRR 1.00 on all 38 role-question pairs the role may answer (12 roles); 61 of 61 restricted answers withheld. |
| **Filter latency** | Building the filter: 0.04 ms. Whole retrieval on the demo corpus (embed + filtered search + re-check): 9.9 ms p50, 23 ms p95. Embedded-mode scan of 5,000 chunks: 454 ms p50 filtered against 37 ms unfiltered - see the caveat below. |
| **Audit coverage** | 122 of 122 requests left a record (100%), across 13 kinds of request; hash chains intact. |
| **Re-index time** | Permission change: 51 ms p50 for a 300-chunk document, nothing re-embedded; in force at database commit. Content re-index: 393 ms for 300 chunks; a 103-document tenant in 3.8 s. |

How to read these:

- **The accuracy figure is easy to hit.** The 13 labelled questions share words with their
  documents and the embedder is lexical. 100% says the pipeline is wired correctly and that
  filtering does not cost recall; it says nothing about paraphrased questions. The lexical
  embedder also discards hits that contain fewer than half of the question's words, which
  keeps one shared common word from producing an irrelevant answer.
- **The filter-latency gap is an embedded-mode artefact, and it is large.** Embedded Qdrant
  evaluates the filter in Python against every point and ignores payload indexes, so filtering
  costs about 12x there. That mode is for demos, tests and small corpora. A Qdrant server uses
  the keyword payload indexes this project creates (`tenant_id`, `allowed_groups`, `doc_id`);
  that path has not been measured here. Set `ENTKB_QDRANT_URL` and re-run `entkb eval` to measure it.
- **Re-index times use the hashing embedder**, which is nearly free. With a neural embedder,
  embedding dominates content re-indexing; permission changes stay cheap because they never embed.
- **100% on the leak suite means these 1221 cases**, not a proof. The sensitivity row is what
  makes the number worth something.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `ENTKB_JWT_SECRET` | none - required | signing key, at least 32 bytes; the service refuses to start without it |
| `ENTKB_TOKEN_TTL_MIN` | 30 | token lifetime |
| `ENTKB_DATABASE_URL` | SQLite file in `~/.entkb` | e.g. `postgresql+psycopg://...` |
| `ENTKB_QDRANT_URL` | embedded Qdrant in `~/.entkb/qdrant` | Qdrant server URL |
| `ENTKB_QDRANT_API_KEY` | - | for a secured Qdrant |
| `ENTKB_DATA_DIR` | `~/.entkb` | where local data goes |
| `ENTKB_ANSWERER` | `auto` | `auto`, `extractive`, `claude` or `gemini` |
| `ENTKB_MODEL` | `claude-opus-5-5` / `gemini-3.5-flash-lite` | model for the chosen provider |
| `ENTKB_DEMO` | off | serve the demo-account picker; never in production |

`docker-compose.yml` starts Postgres and a Qdrant server (ports bound to localhost; the Postgres
password must be supplied, there is no default). Install the driver with `--extra postgres`.

## Limitations

- **Not yet run against Postgres or a Qdrant server.** Everything above was verified on SQLite
  and embedded Qdrant. The Postgres-only code paths (advisory lock for the audit chain, row lock
  during index sync) and the payload-index creation for a Qdrant server are written but untested.
- **The default embedder is lexical.** It hashes words; it does not understand meaning, so a
  question phrased with different words than the document will miss. It is there to make the
  tests deterministic and offline. Plug a real model in through the `Embedder` protocol.
- **The Claude and Gemini answer paths have only been exercised with fake clients** (request
  shape, citation mapping, retries, refusal handling) - no live API call was made.
- **Gemini citations are weaker evidence than Claude's.** The check proves the cited document
  exists and was readable by the caller, not that it supports the sentence.
- **Access is group-based, any-of.** No per-user grants, deny rules or attribute policies.
- **Trust anchor is the signing key.** Anyone holding it can mint a token for any account. Use
  an asymmetric algorithm and an identity provider's keys if tokens are issued elsewhere.
- **No login rate limiting**, and unauthenticated requests are audited, so an attacker can grow
  the log. Put both behind a gateway limit.
- **Embedded Qdrant is single-process.** For more than one API worker, use a Qdrant server and
  Postgres.

## Layout

```
src/entkb/
  vectorstore.py   the access filter and the only search path
  service.py       ingestion, permission changes, retrieval (gate 2), answers
  security.py      password hashing, JWT, Principal
  audit.py         hash-chained audit log
  generation.py    Claude, Gemini and extractive answerers
  api.py           FastAPI endpoints
  leakcheck.py     the leak probe and the deliberately broken variants
  evaluate.py      the five measurements
  data/seed.json   two fictional tenants, users, documents, labelled questions
tests/             leak, permission-change, tenancy, audit, auth, retrieval
```
