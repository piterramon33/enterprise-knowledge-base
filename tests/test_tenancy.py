"""Two tenants share the service, and group names collide on purpose: both have
"finance" and "all-staff", and both have documents keyed "salary-bands-2026"."""

from __future__ import annotations

import pytest

from entkb.security import Principal
from entkb.vectorstore import build_access_filter, collection_for, validate_tenant_id

from conftest import cited_doc_ids, doc_id


def test_same_group_name_in_another_tenant_grants_nothing(api, kb):
    acme_salary = doc_id(kb, "acme", "salary-bands-2026")
    globex_salary = doc_id(kb, "globex", "salary-bands-2026")
    assert acme_salary != globex_salary

    # Gina is in Globex "finance", which may read Globex's salary bands.
    gina = api.ask("gina@globex.example", "What is the salary band for a dispatcher?")
    assert cited_doc_ids(gina) == {globex_salary}
    assert "51,000 to 64,000" in gina.json()["answer"]

    # Alice is in Acme "finance". The matching group name must not carry over.
    for question in ("What is the salary band for a dispatcher?", "SB-GLBX-2Z8T"):
        alice = api.ask("alice@acme.example", question)
        assert globex_salary not in cited_doc_ids(alice)
        assert "51,000" not in alice.text and "SB-GLBX-2Z8T" not in alice.text


def test_same_question_gets_each_tenants_own_answer(api):
    question = "How many days of paid time off do employees get?"
    acme = api.ask("eric@acme.example", question).json()["answer"]
    globex = api.ask("omar@globex.example", question).json()["answer"]
    assert "25 days" in acme and "20 days" not in acme
    assert "20 days" in globex and "25 days" not in globex


def test_each_tenant_has_its_own_collection(kb):
    assert collection_for("acme") != collection_for("globex")
    acme_total = kb.store.count_chunks("acme")
    globex_total = kb.store.count_chunks("globex")
    assert acme_total > 0 and globex_total > 0
    # nothing from one tenant is stored in the other's collection
    assert kb.store.count_chunks("globex", doc_id(kb, "acme", "salary-bands-2026")) == 0
    assert kb.store.count_chunks("acme", doc_id(kb, "globex", "salary-bands-2026")) == 0


def test_admin_cannot_write_into_another_tenant(api, kb):
    ivan = kb.authenticate(api.headers("ivan@acme.example")["Authorization"].split()[1])
    from entkb.service import Forbidden

    with pytest.raises(Forbidden):
        kb.ingest_document(tenant_id="globex", doc_key="planted", title="Planted",
                           content="planted", allowed_groups=["all-staff"], actor=ivan)
    assert doc_id(kb, "globex", "planted") is None


def test_admin_listing_is_limited_to_own_tenant(api, client, kb):
    listing = client.get("/documents", params={"all": "true"},
                         headers=api.headers("greg@globex.example")).json()
    assert {d["doc_key"] for d in listing} == {
        "employee-handbook", "salary-bands-2026", "route-optimization-playbook"}
    assert doc_id(kb, "acme", "salary-bands-2026") not in {d["id"] for d in listing}


@pytest.mark.parametrize("bad", ["", "Acme", "a/b", "../globex", "acme globex", "x" * 64, None])
def test_tenant_ids_that_could_escape_a_collection_name_are_rejected(bad):
    with pytest.raises(ValueError):
        validate_tenant_id(bad)


def test_filter_always_pins_the_tenant_and_fails_closed_without_groups():
    principal = Principal("u1", "acme", "a@acme.example", frozenset({"finance", "all-staff"}))
    flt = build_access_filter(principal)
    conditions = {c.key: c.match for c in flt.must}
    assert conditions["tenant_id"].value == "acme"
    assert conditions["allowed_groups"].any == ["all-staff", "finance"]
    assert not flt.should and not flt.must_not

    assert build_access_filter(Principal("u2", "acme", "n@acme.example", frozenset())) is None
    assert build_access_filter(Principal("u3", "acme", "n@acme.example", frozenset({""}))) is None
    with pytest.raises(ValueError):
        build_access_filter(Principal("u4", "../globex", "x@x.example", frozenset({"finance"})))
