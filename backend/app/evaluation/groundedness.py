"""Groundedness evaluation: LLM-as-judge + optional NLI cross-check.

Pipeline
--------
1. Split the LLM answer into individual claims/sentences.
2. For each claim, ask the judge LLM: "Is this claim fully supported by the
   provided context?" — returns a structured JSON verdict.
3. Optionally cross-check with an NLI model (entailment vs. not-entailment).
4. Groundedness score  = supported_claims / total_claims
   Hallucination rate  = 1 - groundedness_score

The judge prompt deliberately asks for JSON so the verdict is machine-readable
and not dependent on free-form phrasing.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

from app.core.settings import settings

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# Data types
# ------------------------------------------------------------------ #

@dataclass
class ClaimVerdict:
    claim: str
    supported: bool
    explanation: str = ""
    nli_label: str = ""       # ENTAILMENT / NEUTRAL / CONTRADICTION (if NLI enabled)


@dataclass
class GroundednessResult:
    answer: str
    context: str
    claims: list[ClaimVerdict] = field(default_factory=list)
    groundedness_score: float = 0.0   # fraction of supported claims
    hallucination_rate: float = 0.0   # 1 - groundedness_score
    total_claims: int = 0
    supported_claims: int = 0
    skipped: bool = False             # True when answer is a refusal or empty


# ------------------------------------------------------------------ #
# Prompts
# ------------------------------------------------------------------ #

_SPLIT_SYSTEM = """\
You are a precise text analyst. Split the given answer into individual \
factual claims — one claim per line. Each claim must be a single, \
self-contained statement. Output only the claims, one per line, with no \
numbering, bullets, or extra commentary.\
"""

_JUDGE_SYSTEM = """\
You are a strict factual verifier. You will be given a context passage and a \
single claim. Determine whether the claim is FULLY supported by the context.

Respond with ONLY valid JSON in this exact format:
{"supported": true, "explanation": "one sentence reason"}

Rules:
- "supported" must be true only if the claim is directly entailed by the context.
- If the claim goes beyond, contradicts, or is absent from the context, set "supported" to false.
- Do not use any external knowledge.
"""


# ------------------------------------------------------------------ #
# Core functions
# ------------------------------------------------------------------ #

def split_into_claims(answer: str, llm) -> list[str]:
    """Use the LLM to split an answer into individual factual claims."""
    if not answer.strip():
        return []
    try:
        response = llm.complete(
            system=_SPLIT_SYSTEM,
            user=f"Answer to split:\n{answer}",
        )
        lines = [l.strip() for l in response.text.splitlines() if l.strip()]
        return lines
    except Exception as e:
        logger.warning("Claim splitting failed: %s — falling back to sentence split", e)
        # Fallback: split on sentence boundaries
        return [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if s.strip()]


def judge_claim(claim: str, context: str, llm) -> ClaimVerdict:
    """Ask the judge LLM whether a single claim is supported by context."""
    prompt = f"Context:\n{context}\n\nClaim: {claim}"
    try:
        response = llm.complete(system=_JUDGE_SYSTEM, user=prompt)
        raw = response.text.strip()
        # Strip markdown code fences if present
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
        verdict = json.loads(raw)
        return ClaimVerdict(
            claim=claim,
            supported=bool(verdict.get("supported", False)),
            explanation=verdict.get("explanation", ""),
        )
    except Exception as e:
        logger.warning("Judge failed for claim %r: %s — marking as unsupported", claim[:60], e)
        return ClaimVerdict(claim=claim, supported=False, explanation=f"Judge error: {e}")


def _nli_check(claim: str, context: str) -> str:
    """Run NLI model and return label: ENTAILMENT, NEUTRAL, or CONTRADICTION."""
    try:
        from sentence_transformers import CrossEncoder  # type: ignore[import]
    except ImportError:
        return "UNKNOWN"

    from functools import lru_cache

    @lru_cache(maxsize=1)
    def _load_nli():
        logger.info("Loading NLI model: %s", settings.nli_model)
        return CrossEncoder(settings.nli_model)

    model = _load_nli()
    score = model.predict([(context, claim)])
    # CrossEncoder NLI models return scores for [contradiction, entailment, neutral]
    labels = ["CONTRADICTION", "ENTAILMENT", "NEUTRAL"]
    idx = int(score.argmax())
    return labels[idx] if idx < len(labels) else "UNKNOWN"


def evaluate_groundedness(
    answer: str,
    context: str,
    llm,
) -> GroundednessResult:
    """Evaluate whether an answer is grounded in the provided context.

    Args:
        answer: The LLM-generated answer to evaluate.
        context: The concatenated retrieved chunk texts used to generate the answer.
        llm: A BaseLLM instance for claim splitting and judging.

    Returns:
        GroundednessResult with per-claim verdicts and aggregate scores.
    """
    from app.generation.citation_parser import is_refusal

    result = GroundednessResult(answer=answer, context=context)

    # Refusals are perfectly grounded (the system correctly said "I don't know")
    if is_refusal(answer) or not answer.strip():
        result.skipped = True
        result.groundedness_score = 1.0
        result.hallucination_rate = 0.0
        return result

    claims = split_into_claims(answer, llm)
    if not claims:
        result.skipped = True
        return result

    for claim in claims:
        verdict = judge_claim(claim, context, llm)
        if settings.nli_enabled:
            verdict.nli_label = _nli_check(claim, context)
            # If NLI says CONTRADICTION, override LLM verdict
            if verdict.nli_label == "CONTRADICTION":
                verdict.supported = False
                verdict.explanation += " [NLI: CONTRADICTION]"
        result.claims.append(verdict)

    result.total_claims = len(result.claims)
    result.supported_claims = sum(1 for c in result.claims if c.supported)

    if result.total_claims > 0:
        result.groundedness_score = result.supported_claims / result.total_claims
    result.hallucination_rate = 1.0 - result.groundedness_score

    logger.debug(
        "Groundedness: %d/%d claims supported (score=%.3f)",
        result.supported_claims, result.total_claims, result.groundedness_score,
    )
    return result
