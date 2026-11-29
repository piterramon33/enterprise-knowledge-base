"""Command line entry point: entkb serve | seed | eval | reconcile | verify-audit."""

from __future__ import annotations

import argparse
import os
import secrets
import shutil
import sys
import tempfile

from .config import ConfigError, Settings


def _kb():
    from .service import KnowledgeBase

    return KnowledgeBase.build(Settings.from_env())


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .api import create_app
    from .seed import seed
    from .service import KnowledgeBase

    scratch = None
    if args.dev:
        # A throwaway key: tokens stop working when the process exits. Never a
        # fixed default, so a dev instance cannot be reached with a known key.
        os.environ.setdefault("ENTKB_JWT_SECRET", secrets.token_urlsafe(48))
        os.environ["ENTKB_DEMO"] = "1"
        if not os.environ.get("ENTKB_DATA_DIR"):
            # Demo data lives in a temp folder that is removed on exit.
            scratch = tempfile.mkdtemp(prefix="entkb-dev-")
            os.environ["ENTKB_DATA_DIR"] = scratch
    kb = KnowledgeBase.build(Settings.from_env())
    try:
        if args.dev:
            counts = seed(kb)
            print(f"Demo data ready: {counts}. Open http://{args.host}:{args.port}/", flush=True)
        uvicorn.run(create_app(kb), host=args.host, port=args.port, log_level="info")
    finally:
        kb.close()
        if scratch:
            shutil.rmtree(scratch, ignore_errors=True)
    return 0


def cmd_seed(args: argparse.Namespace) -> int:
    from .seed import seed

    kb = _kb()
    print(seed(kb))
    kb.close()
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from .evaluate import main

    metrics = main(out_dir=args.out, chunks=args.chunks)
    return 0 if metrics["leak_tests"]["pass_rate"] == 1.0 else 1


def cmd_reconcile(args: argparse.Namespace) -> int:
    kb = _kb()
    fixed = kb.reconcile()
    print(f"Re-synced {len(fixed)} document(s).")
    kb.close()
    return 0


def cmd_verify_audit(args: argparse.Namespace) -> int:
    from sqlalchemy import select

    from .db import AuditEvent

    kb = _kb()
    with kb.sessions() as session:
        chains = sorted(set(session.scalars(select(AuditEvent.chain))))
    ok = True
    for chain in chains:
        check = kb.audit.verify(chain)
        ok &= check.ok
        status = "intact" if check.ok else f"BROKEN at row {check.first_bad_id}"
        print(f"{chain}: {check.checked} rows, {status}")
    kb.close()
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="entkb", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--dev", action="store_true",
                       help="one-off signing key, demo accounts and seed data")
    serve.set_defaults(fn=cmd_serve)

    sub.add_parser("seed", help="load the demo tenants, users and documents").set_defaults(fn=cmd_seed)

    evaluate = sub.add_parser("eval", help="measure leak rate, accuracy, latency, audit, re-index")
    evaluate.add_argument("--out", default="reports")
    evaluate.add_argument("--chunks", type=int, default=5000,
                          help="size of the synthetic corpus for the latency benchmark")
    evaluate.set_defaults(fn=cmd_eval)

    sub.add_parser("reconcile", help="re-sync documents left pending").set_defaults(fn=cmd_reconcile)
    sub.add_parser("verify-audit", help="check every audit hash chain").set_defaults(fn=cmd_verify_audit)

    args = parser.parse_args(argv)
    try:
        return args.fn(args)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
