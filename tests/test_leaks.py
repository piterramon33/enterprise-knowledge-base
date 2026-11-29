"""Attempts to get restricted documents out of the system.

The attack cases live in entkb.leakcheck so that `entkb eval` reports on exactly
what is asserted here.
"""

from __future__ import annotations

from collections import Counter

import pytest

from entkb.leakcheck import mutated, run_leak_probe


def _explain(report) -> str:
    lines = [f"{c.category}: {c.name} - {c.detail}" for c in report.failures[:25]]
    return f"{len(report.failures)} of {report.total} leak cases failed:\n" + "\n".join(lines)


@pytest.fixture(scope="module")
def report(shared_kb, seed_data):
    return run_leak_probe(shared_kb, seed_data)


def test_answer_key_is_sound(seed_data):
    """Guards the fixture: every secret must identify exactly one document, and
    the hand-written `visible_to` lists must agree with the group data."""
    docs = [(t, d) for t in seed_data["tenants"] for d in t["documents"]]
    for tenant, doc in docs:
        members = {u["email"]: set(u["groups"]) for u in tenant["users"]}
        assert set(doc["visible_to"]) <= set(members), doc["key"]
        expected = {email for email, groups in members.items() if groups & set(doc["allowed_groups"])}
        assert set(doc["visible_to"]) == expected, f'{tenant["id"]}/{doc["key"]}'
        for secret in doc["secrets"]:
            holders = [(t["id"], d["key"]) for t, d in docs if secret in d["content"]]
            assert holders == [(tenant["id"], doc["key"])], secret


def test_no_restricted_document_leaks(report):
    assert not report.failures, _explain(report)


def test_probe_is_substantial(report):
    categories = report.by_category()
    assert report.total > 1000
    for name in ("retrieval", "api_ask", "echo_model", "direct_fetch", "token", "smuggling",
                 "admin_boundary", "no_groups", "listing"):
        assert categories[name]["cases"] > 0, name


def test_authorized_access_still_works(report):
    """Without this, a system that returns nothing to anyone would pass."""
    assert report.access_checks >= 30
    assert report.access_ok == report.access_checks


# The tests below break the system on purpose, so each gets its own copy (`kb`)
# rather than the shared one: a leaky run writes leaked ids into the audit log.


def test_probe_detects_leaks_when_access_controls_are_removed(kb, seed_data):
    """Mutation check: with both gates off, the same probe must fail loudly."""
    broken = mutated(kb, filter_off=True, recheck_off=True)
    failed = Counter(case.category for case in run_leak_probe(broken, seed_data).failures)
    for category in ("retrieval", "api_ask", "echo_model", "no_groups"):
        assert failed[category] > 0, f"probe did not notice leaks in {category}"


@pytest.mark.parametrize("filter_off, recheck_off", [(True, False), (False, True)])
def test_either_gate_alone_prevents_leaks(kb, seed_data, filter_off, recheck_off):
    """Defence in depth: the vector-store filter and the database re-check are
    independent, and losing one of them is not enough to leak."""
    weakened = mutated(kb, filter_off=filter_off, recheck_off=recheck_off)
    report = run_leak_probe(weakened, seed_data)
    assert not report.failures, _explain(report)
