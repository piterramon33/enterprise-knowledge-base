"""HTTP API.

The request body of /ask carries a question and nothing else that matters:
tenant, identity and groups come from the verified bearer token. Unknown
fields are rejected rather than ignored, so a client cannot believe it has
narrowed or widened its own access.
"""

# No `from __future__ import annotations` here: the dependency aliases below are
# local to create_app(), and FastAPI can only see them as real objects.

import logging
import uuid
from contextlib import asynccontextmanager
from importlib import resources
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel, ConfigDict, Field

from .config import Settings
from .db import AuditEvent, Document
from .security import AuthError, Principal
from .service import MAX_QUESTION_CHARS, Forbidden, InvalidInput, KnowledgeBase, NotFound

log = logging.getLogger("entkb")
_UNAUTHENTICATED = {"detail": "Not authenticated"}
_BEARER = {"WWW-Authenticate": "Bearer"}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AskIn(_Strict):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    top_k: int | None = Field(default=None, ge=1, le=20)


class DocumentIn(_Strict):
    doc_key: str = Field(min_length=1, max_length=200, pattern=r"^[A-Za-z0-9][A-Za-z0-9._\-]*$")
    title: str = Field(min_length=1, max_length=300)
    content: str = Field(min_length=1, max_length=2_000_000)
    allowed_groups: list[str]


class AclIn(_Strict):
    allowed_groups: list[str]


class GroupsIn(_Strict):
    groups: list[str]


def _doc_summary(doc: Document, *, manage: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {"id": doc.id, "doc_key": doc.doc_key, "title": doc.title}
    if manage:
        out.update(
            allowed_groups=list(doc.allowed_groups or []),
            acl_version=doc.acl_version,
            content_version=doc.content_version,
            chunk_count=doc.chunk_count,
            index_state=doc.index_state,
        )
    return out


def _audit_row(event: AuditEvent) -> dict[str, Any]:
    return {
        "id": event.id,
        "ts": event.ts,
        "request_id": event.request_id,
        "actor_email": event.actor_email,
        "actor_groups": event.actor_groups,
        "action": event.action,
        "outcome": event.outcome,
        "query": event.query,
        "retrieved": event.retrieved,
        "used_doc_ids": event.used_doc_ids,
        "detail": event.detail,
        "latency_ms": event.latency_ms,
        "hash": event.hash,
    }


def create_app(kb: KnowledgeBase | None = None) -> FastAPI:
    owns_kb = kb is None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.kb = kb if kb is not None else KnowledgeBase.build(Settings.from_env())
        yield
        if owns_kb:
            app.state.kb.close()

    app = FastAPI(title="Enterprise Knowledge Base", version="0.1.0", lifespan=lifespan)
    if kb is not None:
        app.state.kb = kb
    bearer = OAuth2PasswordBearer(tokenUrl="auth/token", auto_error=False)

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        # Generated here, never taken from the client: it ties a response to
        # its audit rows and must not be forgeable.
        request.state.request_id = str(uuid.uuid4())
        try:
            response = await call_next(request)
        except Exception:
            # Details go to the server log, never to the client; the id lets
            # the two be matched up, and matched to the audit row.
            log.exception("unhandled error, request %s", request.state.request_id)
            response = JSONResponse({"detail": "Internal Server Error"}, status_code=500)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    @app.exception_handler(AuthError)
    async def _auth_error(request: Request, exc: AuthError):
        # One message for every cause; the reason is in the audit log.
        return JSONResponse(_UNAUTHENTICATED, status_code=401, headers=_BEARER)

    @app.exception_handler(Forbidden)
    async def _forbidden(request: Request, exc: Forbidden):
        return JSONResponse({"detail": "Forbidden"}, status_code=403)

    @app.exception_handler(NotFound)
    async def _not_found(request: Request, exc: NotFound):
        return JSONResponse({"detail": "Not found"}, status_code=404)

    @app.exception_handler(InvalidInput)
    async def _bad_value(request: Request, exc: InvalidInput):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    def get_kb(request: Request) -> KnowledgeBase:
        return request.app.state.kb

    Kb = Annotated[KnowledgeBase, Depends(get_kb)]

    def get_principal(
        request: Request, kb: Kb, token: Annotated[str | None, Depends(bearer)]
    ) -> Principal:
        rid, path = request.state.request_id, request.url.path
        if not token:
            kb.audit.record(
                action="auth.rejected",
                outcome="denied",
                request_id=rid,
                detail={"reason": "missing_token", "path": path},
            )
            raise AuthError("missing_token")
        return kb.authenticate(token, request_id=rid, path=path)

    Caller = Annotated[Principal, Depends(get_principal)]

    # -- auth ---------------------------------------------------------------

    @app.post("/auth/token")
    def login(request: Request, kb: Kb, form: Annotated[OAuth2PasswordRequestForm, Depends()]):
        token = kb.login(form.username, form.password, request_id=request.state.request_id)
        return {"access_token": token, "token_type": "bearer"}

    @app.get("/me")
    def me(caller: Caller):
        return {
            "email": caller.email,
            "tenant_id": caller.tenant_id,
            "groups": sorted(caller.groups),
            "is_admin": caller.is_admin,
        }

    # -- questions ----------------------------------------------------------

    @app.post("/ask")
    def ask(request: Request, body: AskIn, kb: Kb, caller: Caller):
        result = kb.ask(
            caller, body.question, top_k=body.top_k, request_id=request.state.request_id
        )
        return {
            "answer": result.answer,
            "citations": [vars(c) for c in result.citations],
            "answerer": result.answerer,
            "warnings": result.warnings,
            "request_id": result.request_id,
        }

    # -- documents ----------------------------------------------------------

    @app.get("/documents")
    def list_documents(kb: Kb, caller: Caller, all: Annotated[bool, Query()] = False):
        docs = kb.list_documents(caller, include_all=all)
        return [_doc_summary(doc, manage=all) for doc in docs]

    @app.get("/documents/{doc_id}")
    def get_document(request: Request, doc_id: str, kb: Kb, caller: Caller):
        doc = kb.get_document(caller, doc_id, request_id=request.state.request_id)
        return {**_doc_summary(doc), "content": doc.content}

    @app.post("/documents", status_code=201)
    def put_document(request: Request, body: DocumentIn, kb: Kb, caller: Caller):
        doc = kb.ingest_document(
            tenant_id=caller.tenant_id,
            doc_key=body.doc_key,
            title=body.title,
            content=body.content,
            allowed_groups=body.allowed_groups,
            actor=caller,
            request_id=request.state.request_id,
        )
        return _doc_summary(doc, manage=True)

    @app.put("/documents/{doc_id}/acl")
    def set_acl(request: Request, doc_id: str, body: AclIn, kb: Kb, caller: Caller):
        doc = kb.set_document_acl(
            caller, doc_id, body.allowed_groups, request_id=request.state.request_id
        )
        return _doc_summary(doc, manage=True)

    @app.delete("/documents/{doc_id}", status_code=204)
    def delete_document(request: Request, doc_id: str, kb: Kb, caller: Caller):
        kb.delete_document(caller, doc_id, request_id=request.state.request_id)

    # -- administration (own tenant only) -----------------------------------

    @app.get("/users")
    def list_users(kb: Kb, caller: Caller):
        return [
            {
                "id": u.id,
                "email": u.email,
                "department": u.department,
                "role": u.role,
                "groups": u.groups,
                "is_admin": u.is_admin,
            }
            for u in kb.list_users(caller)
        ]

    @app.put("/users/{user_id}/groups")
    def set_groups(request: Request, user_id: str, body: GroupsIn, kb: Kb, caller: Caller):
        user = kb.set_user_groups(
            caller, user_id, body.groups, request_id=request.state.request_id
        )
        return {"id": user.id, "email": user.email, "groups": user.groups}

    @app.post("/admin/reconcile")
    def reconcile(kb: Kb, caller: Caller):
        if not caller.is_admin:
            raise Forbidden("admin role required")
        return {"resynced": kb.reconcile(caller.tenant_id)}

    @app.get("/audit")
    def audit(
        kb: Kb,
        caller: Caller,
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
        action: str | None = None,
    ):
        if not caller.is_admin:
            raise Forbidden("admin role required")
        events = kb.audit.events(caller.tenant_id, limit=limit, action=action)
        return [_audit_row(event) for event in events]

    @app.get("/audit/verify")
    def audit_verify(kb: Kb, caller: Caller):
        if not caller.is_admin:
            raise Forbidden("admin role required")
        return vars(kb.audit.verify(caller.tenant_id))

    # -- misc ---------------------------------------------------------------

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/demo/accounts")
    def demo_accounts(kb: Kb):
        """Seed logins for the demo page. Only served when ENTKB_DEMO=1."""
        if not kb.settings.demo:
            raise HTTPException(status_code=404, detail="Not found")
        from .seed import load_seed

        data = load_seed()
        return {
            "password": data["demo_password"],
            "accounts": [
                {
                    "email": user["email"],
                    "tenant": tenant["name"],
                    "label": f'{user["name"]} - {user["department"]} {user["role"]}',
                }
                for tenant in data["tenants"]
                for user in tenant["users"]
            ],
        }

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index():
        return resources.files("entkb").joinpath("static/index.html").read_text(encoding="utf-8")

    return app
