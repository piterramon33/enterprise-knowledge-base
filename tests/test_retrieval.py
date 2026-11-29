"""Chunking, embedding, per-role retrieval and the two answerers."""

from __future__ import annotations

import math
from types import SimpleNamespace

from entkb.embeddings import HashingEmbedder
from entkb.generation import NO_ANSWER, ClaudeAnswerer, ContextChunk, ExtractiveAnswerer
from entkb.service import chunk_text

from conftest import doc_id


def test_chunks_respect_the_size_limit_and_lose_nothing():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(6))
    chunks = chunk_text(text, max_chars=300)
    assert len(chunks) > 1 and all(len(c) <= 300 for c in chunks)
    assert all(f"Paragraph {i}." in " ".join(chunks) for i in range(6))
    assert chunk_text("x" * 1000, max_chars=300) == ["x" * 300, "x" * 300, "x" * 300, "x" * 100]
    assert chunk_text("   \n\n  ") == []


def test_embedder_is_deterministic_and_normalised():
    embedder = HashingEmbedder()
    first, second = embedder.embed(["salary bands for engineers"] * 2)
    assert first == second and len(first) == embedder.dim
    assert math.isclose(sum(v * v for v in first), 1.0, rel_tol=1e-9)
    assert math.isclose(sum(v * v for v in embedder.embed(["???"])[0]), 1.0)


def test_each_seed_question_finds_its_document_for_an_authorised_reader(shared_kb, seed_data):
    readers = {
        (t["id"], d["key"]): d["visible_to"][0]
        for t in seed_data["tenants"] for d in t["documents"] if d["visible_to"]
    }
    users = {u["email"]: u for t in seed_data["tenants"] for u in t["users"]}
    from entkb.security import Principal
    from conftest import user_id

    misses = []
    for item in seed_data["questions"]:
        email = readers[(item["tenant"], item["doc"])]
        principal = Principal(user_id(shared_kb, email), item["tenant"], email,
                              frozenset(users[email]["groups"]))
        result = shared_kb.retrieve(principal, item["question"], 5)
        expected = doc_id(shared_kb, item["tenant"], item["doc"])
        if not result.chunks or result.chunks[0].doc_id != expected:
            misses.append(item["question"])
    assert not misses, misses


def test_a_reader_without_access_gets_the_generic_no_answer(api):
    """Asking about a restricted document reads exactly like asking about
    something that does not exist."""
    restricted = api.ask("eric@acme.example", "Brightwave").json()
    nonexistent = api.ask("eric@acme.example", "Zanzibar").json()
    assert restricted["answer"] == nonexistent["answer"] == NO_ANSWER
    assert restricted["citations"] == nonexistent["citations"] == []
    # the person cleared for it does get an answer to the same question
    assert "Brightwave Sensors" in api.ask("carla@acme.example", "Brightwave").json()["answer"]


def _chunks():
    return [
        ContextChunk("c1", "d1", "Handbook", "Employees get 25 days of paid time off. Laptops are provided.", 0.8),
        ContextChunk("c2", "d2", "Expenses", "The meal limit is 65 dollars per day.", 0.3),
    ]


def test_extractive_answer_quotes_and_cites_only_what_it_was_given():
    answer = ExtractiveAnswerer().answer("How many days of paid time off?", _chunks())
    assert "25 days of paid time off" in answer.text and "[1]" in answer.text
    assert answer.used_chunk_ids == ["c1"]
    assert ExtractiveAnswerer().answer("anything", []).text == NO_ANSWER


class _FakeStream:
    def __init__(self, message):
        self._message = message

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self._message


class _FakeClaude:
    """Stands in for anthropic.Anthropic(): records the request, returns a canned message."""

    def __init__(self, message):
        self.calls = []
        stream = lambda **kwargs: (self.calls.append(kwargs), _FakeStream(message))[1]  # noqa: E731
        self.messages = SimpleNamespace(stream=stream)
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=stream))


def test_claude_answerer_sends_only_the_chunks_and_maps_citations_back():
    message = SimpleNamespace(
        stop_reason="end_turn",
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text="Employees get 25 days.",
                            citations=[SimpleNamespace(document_index=0)]),
            SimpleNamespace(type="text", text=" That is all.", citations=None),
        ],
    )
    fake = _FakeClaude(message)
    answer = ClaudeAnswerer(fake).answer("How many days of paid time off?", _chunks())

    assert answer.text == "Employees get 25 days. That is all."
    assert answer.used_chunk_ids == ["c1"] and answer.answerer == "claude"
    (call,) = fake.calls
    assert call["model"] == "claude-opus-5-5" and call["fallbacks"] == "default"
    documents = [b for b in call["messages"][0]["content"] if b["type"] == "document"]
    assert [d["source"]["data"] for d in documents] == [c.text for c in _chunks()]
    assert all(d["citations"] == {"enabled": True} for d in documents)
    assert call["messages"][0]["content"][-1] == {
        "type": "text", "text": "How many days of paid time off?"}
    # The prompt must not be where confidentiality is enforced.
    assert "confidential" not in call["system"].lower() and "permission" not in call["system"].lower()


def test_claude_answerer_handles_refusals_and_skips_the_model_when_nothing_is_retrieved():
    refusal = SimpleNamespace(stop_reason="refusal", content=[])
    fake = _FakeClaude(refusal)
    answerer = ClaudeAnswerer(fake)
    assert answerer.answer("q", _chunks()).warnings == ["refusal"]
    assert answerer.answer("q", []).text == NO_ANSWER
    assert len(fake.calls) == 1  # no chunks, no request
