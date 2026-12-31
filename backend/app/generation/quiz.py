"""Grounded quiz generation.

Pipeline:
    1. Sample passages (chunks) from the selected documents, spread evenly.
    2. Ask the LLM for questions as strict JSON. Every question must name the
       passage it came from and include a VERBATIM evidence quote.
    3. Validate each question in code. A question is kept only if
         - its structure is valid (MCQ: 4 distinct options + valid answer index),
         - its source label points at a real passage, and
         - its evidence quote actually occurs in that passage's text.
       Anything else is dropped and counted, so groundedness is checked
       deterministically instead of being trusted from the model.
"""

from __future__ import annotations

import json
import logging
import random
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from app.core.settings import settings

logger = logging.getLogger(__name__)

QuestionType = Literal["mcq", "short"]

SYSTEM_PROMPT = """\
You write study quiz questions from provided passages. You use ONLY the \
passages. Never use outside knowledge.

Output rules (strict):
- Respond with ONLY a JSON array. No prose, no markdown fences.
- Each array element is an object with these keys:
    "type":        "mcq" or "short"
    "question":    the question text
    "options":     for "mcq": exactly 4 distinct answer strings; for "short": omit
    "answer":      for "mcq": the integer index (0-3) of the correct option;
                   for "short": a concise correct answer string
    "explanation": one or two sentences explaining the answer
    "source":      the integer label of the passage the question comes from
    "evidence":    an EXACT, word-for-word quote (8 to 30 words) copied from
                   that passage which proves the answer. Do not paraphrase.
- Each question must be answerable from its single source passage.
- For "mcq", the three wrong options must be plausible but clearly wrong \
according to the passage.
- Spread questions across different passages where possible.
"""


@dataclass(slots=True)
class QuizPassage:
    """A chunk offered to the LLM as a numbered passage."""

    label: int
    chunk_id: int
    doc_id: int
    doc_name: str
    page: int
    text: str


@dataclass(slots=True)
class QuizQuestion:
    id: int
    type: QuestionType
    question: str
    answer: str
    explanation: str
    evidence: str
    passage: QuizPassage
    options: list[str] | None = None
    answer_index: int | None = None


@dataclass(slots=True)
class QuizResult:
    questions: list[QuizQuestion] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)  # human-readable drop reasons


# ------------------------------------------------------------------ #
# Passage sampling
# ------------------------------------------------------------------ #

def sample_passages(
    rows: list[Any],
    pool_size: int,
    seed: int | None = None,
) -> list[QuizPassage]:
    """Pick up to ``pool_size`` passages spread evenly across ``rows``.

    ``rows`` are (Chunk, doc_name) pairs ordered by (doc_id, chunk_index).
    Chunks shorter than ``settings.quiz_min_chunk_chars`` are skipped because
    they rarely contain enough content for a good question.
    """
    eligible = [
        (chunk, doc_name)
        for chunk, doc_name in rows
        if len(chunk.text.strip()) >= settings.quiz_min_chunk_chars
    ]
    if not eligible:
        return []

    if len(eligible) > pool_size:
        # Even spacing keeps coverage broad; a seed adds reproducible variety.
        rng = random.Random(seed)
        step = len(eligible) / pool_size
        picks = [
            min(len(eligible) - 1, int(i * step + rng.random() * step))
            for i in range(pool_size)
        ]
        eligible = [eligible[i] for i in sorted(set(picks))]

    return [
        QuizPassage(
            label=i,
            chunk_id=chunk.id,
            doc_id=chunk.doc_id,
            doc_name=doc_name,
            page=chunk.page,
            text=chunk.text,
        )
        for i, (chunk, doc_name) in enumerate(eligible, start=1)
    ]


# ------------------------------------------------------------------ #
# Prompt
# ------------------------------------------------------------------ #

def build_user_message(
    passages: list[QuizPassage],
    num_questions: int,
    question_types: list[QuestionType],
) -> str:
    blocks = [
        f"[{p.label}] Source: {p.doc_name} | Page {p.page}\n{p.text}" for p in passages
    ]
    if set(question_types) == {"mcq"}:
        type_rule = 'Every question must be of type "mcq".'
    elif set(question_types) == {"short"}:
        type_rule = 'Every question must be of type "short".'
    else:
        type_rule = 'Use a mix of "mcq" and "short" questions.'
    return (
        "Passages:\n\n"
        + "\n\n---\n\n".join(blocks)
        + f"\n\n---\n\nWrite exactly {num_questions} questions. {type_rule} "
        "Return only the JSON array."
    )


# ------------------------------------------------------------------ #
# Parsing + validation
# ------------------------------------------------------------------ #

def extract_json_array(raw: str) -> list[Any]:
    """Parse a JSON array from model output, tolerating fences and stray prose."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("["), text.rfind("]")
        if start == -1 or end <= start:
            raise ValueError("Model did not return a JSON array.") from None
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError as e:
            raise ValueError(f"Model returned malformed JSON: {e}") from e
    if isinstance(data, dict):
        # Some models wrap the array: {"questions": [...]}
        for value in data.values():
            if isinstance(value, list):
                return value
        raise ValueError("Model returned a JSON object without a question list.")
    if not isinstance(data, list):
        raise ValueError("Model did not return a JSON array.")
    return data


def _normalize(text: str) -> str:
    """Lowercase and collapse everything except letters/digits to single spaces.

    Makes the evidence check robust to markdown, quotes, hyphenation style and
    whitespace differences while still requiring the same words in order.
    """
    return re.sub(r"[\W_]+", " ", text.lower()).strip()


def evidence_in_passage(evidence: str, passage_text: str) -> bool:
    norm_ev = _normalize(evidence)
    if len(norm_ev) < settings.quiz_min_evidence_chars:
        return False
    return norm_ev in _normalize(passage_text)


def validate_questions(
    raw_items: list[Any],
    passages: list[QuizPassage],
    allowed_types: list[QuestionType],
    limit: int,
) -> QuizResult:
    """Keep only well-formed, verifiably grounded questions (max ``limit``)."""
    by_label = {p.label: p for p in passages}
    result = QuizResult()
    seen_questions: set[str] = set()

    for idx, item in enumerate(raw_items, start=1):
        if len(result.questions) >= limit:
            break

        def drop(reason: str) -> None:
            result.dropped.append(f"Q{idx}: {reason}")

        if not isinstance(item, dict):
            drop("not an object")
            continue

        qtype = item.get("type")
        if qtype not in ("mcq", "short") or qtype not in allowed_types:
            drop(f"unsupported type {qtype!r}")
            continue

        question = str(item.get("question", "")).strip()
        explanation = str(item.get("explanation", "")).strip()
        evidence = str(item.get("evidence", "")).strip()
        if not question:
            drop("empty question")
            continue
        key = _normalize(question)
        if key in seen_questions:
            drop("duplicate question")
            continue

        try:
            label = int(item.get("source"))
        except (TypeError, ValueError):
            drop("missing or invalid source label")
            continue
        passage = by_label.get(label)
        if passage is None:
            drop(f"source label {label} does not exist")
            continue

        if not evidence_in_passage(evidence, passage.text):
            drop("evidence quote not found verbatim in the cited passage")
            continue

        options: list[str] | None = None
        answer_index: int | None = None
        if qtype == "mcq":
            raw_options = item.get("options")
            if not isinstance(raw_options, list) or len(raw_options) != 4:
                drop("mcq needs exactly 4 options")
                continue
            options = [str(o).strip() for o in raw_options]
            if any(not o for o in options) or len({_normalize(o) for o in options}) != 4:
                drop("mcq options empty or not distinct")
                continue
            try:
                answer_index = int(item.get("answer"))
            except (TypeError, ValueError):
                drop("mcq answer is not an option index")
                continue
            if not 0 <= answer_index <= 3:
                drop("mcq answer index out of range")
                continue
            answer = options[answer_index]
        else:
            answer = str(item.get("answer", "")).strip()
            if not answer:
                drop("empty short answer")
                continue

        seen_questions.add(key)
        result.questions.append(
            QuizQuestion(
                id=len(result.questions) + 1,
                type=qtype,
                question=question,
                answer=answer,
                explanation=explanation,
                evidence=evidence,
                passage=passage,
                options=options,
                answer_index=answer_index,
            )
        )

    return result
