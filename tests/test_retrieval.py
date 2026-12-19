"""Chunking, embedding, per-role retrieval and the two answerers."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from entkb.config import Settings
from entkb.embeddings import HashingEmbedder
from entkb.generation import (
    NO_ANSWER,
    ClaudeAnswerer,
    ContextChunk,
    ExtractiveAnswerer,
    GeminiAnswerer,
    make_answerer,
    resolve_markers,
)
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


def test_extractive_citation_numbers_follow_the_citation_list():
    """Only the second chunk is used, so it is citation 1 - not 2."""
    answer = ExtractiveAnswerer().answer("meal limit", _chunks())
    assert answer.used_chunk_ids == ["c2"] and answer.text.endswith("[1]")


def test_model_typed_markers_are_checked_and_renumbered():
    text, used, dropped = resolve_markers("Meals: 65 [2]. Leave: 25 [1, 2]. Other [9].", _chunks())
    assert text == "Meals: 65 [1]. Leave: 25 [2, 1]. Other."
    assert used == ["c2", "c1"] and dropped


class _FakeGemini:
    """Stands in for genai.Client(): returns or raises each outcome in turn."""

    def __init__(self, *outcomes):
        self.calls, self.outcomes = [], list(outcomes)
        self.models = SimpleNamespace(generate_content=self._generate)

    def _generate(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _gemini_reply(text, finish="STOP"):
    return SimpleNamespace(
        text=text, prompt_feedback=None,
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name=finish))],
    )


def _gemini_error(code):
    from google.genai import errors

    return errors.APIError(code, {"error": {"message": "simulated", "status": "X"}})


def test_gemini_answerer_sends_only_the_chunks_and_maps_citations_back():
    fake = _FakeGemini(_gemini_reply("The limit is 65 dollars [2]."))
    answer = GeminiAnswerer(fake).answer("What is the meal limit?", _chunks())
    assert answer.text == "The limit is 65 dollars [1]."
    assert answer.used_chunk_ids == ["c2"] and answer.answerer == "gemini" and not answer.warnings
    (call,) = fake.calls
    assert call["contents"] == (
        "Documents:\n\n[1] Handbook\nEmployees get 25 days of paid time off. Laptops are provided."
        "\n\n[2] Expenses\nThe meal limit is 65 dollars per day."
        "\n\nQuestion: What is the meal limit?"
    )
    assert call["config"].http_options.timeout == 60_000


def test_gemini_retries_then_falls_back_to_excerpts():
    waits = []
    recovered = _FakeGemini(_gemini_error(503), _gemini_reply("25 days [1]."))
    assert GeminiAnswerer(recovered, sleep=waits.append).answer("q", _chunks()).text == "25 days [1]."
    assert waits == [2.0]

    down = _FakeGemini(_gemini_error(429), ConnectionError(), _gemini_error(503))
    answer = GeminiAnswerer(down, sleep=waits.append).answer("paid time off", _chunks())
    assert answer.answerer == "extractive" and "unavailable" in answer.warnings[0]


def test_gemini_surfaces_bad_credentials_and_handles_refusals():
    from google.genai import errors

    rejected = _FakeGemini(_gemini_error(400))
    with pytest.raises(errors.APIError):
        GeminiAnswerer(rejected).answer("q", _chunks())
    assert len(rejected.calls) == 1  # not retried

    declined = GeminiAnswerer(_FakeGemini(_gemini_reply(None, "SAFETY")))
    assert declined.answer("q", _chunks()).warnings == ["refusal"]
    idle = _FakeGemini()
    assert GeminiAnswerer(idle).answer("q", []).text == NO_ANSWER and not idle.calls


def test_auto_picks_a_provider_from_the_keys_present(monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings(jwt_secret="x" * 64, database_url="sqlite://")
    assert make_answerer(settings).name == "extractive"
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    chosen = make_answerer(settings)
    assert chosen.name == "gemini" and chosen.model == "gemini-3.5-flash-lite"
