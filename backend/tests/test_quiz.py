"""Tests for grounded quiz generation (logic + POST /quiz)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.settings import settings
from app.db.models import Base, Chunk, Document
from app.db.session import get_db
from app.generation import quiz as quiz_lib
from app.generation.llm import LLMResponse
from app.main import app

PASSAGE_TEXT = (
    "Photosynthesis is the process by which green plants convert light energy "
    "into chemical energy stored in glucose. It takes place mainly in the "
    "chloroplasts, where chlorophyll absorbs sunlight. Oxygen is released as a "
    "by-product of the light-dependent reactions in this process."
)
PASSAGE_TWO = (
    "Mitochondria are organelles that generate most of the cell's supply of "
    "adenosine triphosphate, which is used as a source of chemical energy. "
    "They have their own DNA and are often called the powerhouse of the cell "
    "because of this central role in cellular respiration."
)


def _passages() -> list[quiz_lib.QuizPassage]:
    return [
        quiz_lib.QuizPassage(1, 11, 1, "bio.pdf", 1, PASSAGE_TEXT),
        quiz_lib.QuizPassage(2, 12, 1, "bio.pdf", 2, PASSAGE_TWO),
    ]


def _mcq(**over):
    base = {
        "type": "mcq",
        "question": "Where does photosynthesis mainly take place?",
        "options": ["Chloroplasts", "Mitochondria", "Nucleus", "Ribosomes"],
        "answer": 0,
        "explanation": "It happens in chloroplasts.",
        "source": 1,
        "evidence": "It takes place mainly in the chloroplasts, where chlorophyll absorbs sunlight",
    }
    base.update(over)
    return base


def _short(**over):
    base = {
        "type": "short",
        "question": "What is released as a by-product of the light-dependent reactions?",
        "answer": "Oxygen",
        "explanation": "Oxygen is a by-product.",
        "source": 1,
        "evidence": "Oxygen is released as a by-product of the light-dependent reactions",
    }
    base.update(over)
    return base


# ------------------------------------------------------------------ #
# extract_json_array
# ------------------------------------------------------------------ #

def test_extract_plain_array():
    assert quiz_lib.extract_json_array('[{"a": 1}]') == [{"a": 1}]


def test_extract_strips_markdown_fences():
    assert quiz_lib.extract_json_array('```json\n[{"a": 1}]\n```') == [{"a": 1}]


def test_extract_finds_array_inside_prose():
    assert quiz_lib.extract_json_array('Here you go: [{"a": 1}] Enjoy!') == [{"a": 1}]


def test_extract_unwraps_object_with_list():
    assert quiz_lib.extract_json_array('{"questions": [{"a": 1}]}') == [{"a": 1}]


def test_extract_raises_on_garbage():
    with pytest.raises(ValueError):
        quiz_lib.extract_json_array("I cannot do that.")


# ------------------------------------------------------------------ #
# validate_questions
# ------------------------------------------------------------------ #

def test_valid_mcq_and_short_are_kept():
    res = quiz_lib.validate_questions([_mcq(), _short()], _passages(), ["mcq", "short"], 5)
    assert [q.type for q in res.questions] == ["mcq", "short"]
    assert res.questions[0].answer == "Chloroplasts"
    assert res.questions[0].answer_index == 0
    assert res.dropped == []


def test_evidence_check_ignores_case_punctuation_and_markdown():
    ev = "IT TAKES PLACE mainly in the *chloroplasts*, where chlorophyll absorbs sunlight!"
    res = quiz_lib.validate_questions([_mcq(evidence=ev)], _passages(), ["mcq"], 5)
    assert len(res.questions) == 1


def test_fabricated_evidence_is_dropped():
    bad = _mcq(evidence="Chloroplasts were discovered in 1837 by Hugo von Mohl in Germany")
    res = quiz_lib.validate_questions([bad], _passages(), ["mcq"], 5)
    assert res.questions == []
    assert "evidence" in res.dropped[0]


def test_evidence_from_wrong_passage_is_dropped():
    # Evidence is from passage 2 but the question cites passage 1
    bad = _short(evidence="Mitochondria are organelles that generate most of the cell's supply")
    res = quiz_lib.validate_questions([bad], _passages(), ["short"], 5)
    assert res.questions == []


def test_too_short_evidence_is_dropped():
    res = quiz_lib.validate_questions([_short(evidence="Oxygen")], _passages(), ["short"], 5)
    assert res.questions == []


def test_nonexistent_source_label_is_dropped():
    res = quiz_lib.validate_questions([_mcq(source=9)], _passages(), ["mcq"], 5)
    assert res.questions == []
    assert "does not exist" in res.dropped[0]


@pytest.mark.parametrize(
    "override",
    [
        {"options": ["A", "B", "C"]},                      # only 3 options
        {"options": ["A", "A", "B", "C"]},                 # duplicates
        {"options": ["A", "B", "C", ""]},                  # empty option
        {"answer": 4},                                     # out of range
        {"answer": "Chloroplasts"},                        # not an index
    ],
)
def test_malformed_mcq_is_dropped(override):
    res = quiz_lib.validate_questions([_mcq(**override)], _passages(), ["mcq"], 5)
    assert res.questions == []
    assert len(res.dropped) == 1


def test_disallowed_type_is_dropped():
    res = quiz_lib.validate_questions([_short()], _passages(), ["mcq"], 5)
    assert res.questions == []


def test_duplicate_questions_are_dropped():
    res = quiz_lib.validate_questions([_short(), _short()], _passages(), ["short"], 5)
    assert len(res.questions) == 1
    assert "duplicate" in res.dropped[0]


def test_limit_is_respected():
    items = [_short(question=f"Question number {i} about oxygen?") for i in range(5)]
    res = quiz_lib.validate_questions(items, _passages(), ["short"], 2)
    assert len(res.questions) == 2


def test_non_dict_items_are_dropped():
    res = quiz_lib.validate_questions(["oops", 5, None], _passages(), ["mcq"], 5)
    assert res.questions == []
    assert len(res.dropped) == 3


# ------------------------------------------------------------------ #
# sample_passages
# ------------------------------------------------------------------ #

def _rows(n: int, length: int = 300):
    return [
        (SimpleNamespace(id=i, doc_id=1, page=1, chunk_index=i, text="x" * length), "d.pdf")
        for i in range(n)
    ]


def test_sample_skips_short_chunks():
    rows = _rows(3, length=50)
    assert quiz_lib.sample_passages(rows, 5) == []


def test_sample_caps_pool_and_labels_sequentially():
    out = quiz_lib.sample_passages(_rows(40), 6, seed=1)
    assert 1 <= len(out) <= 6
    assert [p.label for p in out] == list(range(1, len(out) + 1))


def test_sample_is_deterministic_for_a_seed():
    a = quiz_lib.sample_passages(_rows(40), 6, seed=7)
    b = quiz_lib.sample_passages(_rows(40), 6, seed=7)
    assert [p.chunk_id for p in a] == [p.chunk_id for p in b]


# ------------------------------------------------------------------ #
# POST /quiz
# ------------------------------------------------------------------ #

@pytest.fixture()
def quiz_client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(settings, "index_dir", tmp_path / "index")
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    with SessionLocal() as db:
        doc = Document(
            filename="s.pdf", original_name="bio.pdf", file_type="pdf",
            total_pages=2, total_chunks=2,
        )
        db.add(doc)
        db.flush()
        db.add_all(
            [
                Chunk(doc_id=doc.id, page=1, chunk_index=0, text=PASSAGE_TEXT),
                Chunk(doc_id=doc.id, page=2, chunk_index=1, text=PASSAGE_TWO),
            ]
        )
        db.commit()
        doc_id = doc.id

    def override():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override
    try:
        with TestClient(app) as client:
            yield client, doc_id
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def _fake_llm(text: str):
    class _LLM:
        def complete(self, system: str, user: str) -> LLMResponse:
            return LLMResponse(text=text, input_tokens=10, output_tokens=20, model="fake")

    return _LLM()


def test_quiz_endpoint_returns_grounded_questions_with_citations(quiz_client):
    client, _ = quiz_client
    payload = json.dumps([_mcq(), _short(), _short(question="Fabricated?", evidence="made up words that are nowhere in the text")])
    with patch("app.api.quiz.get_llm", return_value=_fake_llm(payload)):
        r = client.post("/quiz", json={"num_questions": 3})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["requested"] == 3
    assert body["generated"] == 2
    assert body["dropped"] == 1
    assert body["model"] == "fake"
    q = body["questions"][0]
    assert q["citation"]["doc_name"] == "bio.pdf"
    assert q["citation"]["page"] == 1
    assert q["evidence"]


def test_quiz_endpoint_handles_fenced_json(quiz_client):
    client, _ = quiz_client
    payload = "```json\n" + json.dumps([_short()]) + "\n```"
    with patch("app.api.quiz.get_llm", return_value=_fake_llm(payload)):
        r = client.post("/quiz", json={"num_questions": 1, "question_types": ["short"]})
    assert r.status_code == 200
    assert r.json()["generated"] == 1


def test_quiz_endpoint_502_on_unparseable_output(quiz_client):
    client, _ = quiz_client
    with patch("app.api.quiz.get_llm", return_value=_fake_llm("Sorry, no.")):
        r = client.post("/quiz", json={"num_questions": 2})
    assert r.status_code == 502
    assert "valid quiz JSON" in r.json()["detail"]


def test_quiz_endpoint_unknown_doc_is_404(quiz_client):
    client, _ = quiz_client
    r = client.post("/quiz", json={"doc_ids": [999], "num_questions": 2})
    assert r.status_code == 404


def test_quiz_endpoint_rejects_too_many_questions(quiz_client):
    client, _ = quiz_client
    r = client.post("/quiz", json={"num_questions": 999})
    assert r.status_code == 422


def test_quiz_endpoint_422_when_no_documents(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(settings, "index_dir", tmp_path / "index")
    engine = create_engine(
        "sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine)

    def override():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override
    try:
        with TestClient(app) as client:
            r = client.post("/quiz", json={"num_questions": 2})
        assert r.status_code == 422
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_quiz_endpoint_maps_llm_runtime_error_to_502(quiz_client):
    client, _ = quiz_client

    class _Boom:
        def complete(self, system: str, user: str):
            raise RuntimeError("Groq API error: rate limited")

    with patch("app.api.quiz.get_llm", return_value=_Boom()):
        r = client.post("/quiz", json={"num_questions": 2})
    assert r.status_code == 502
