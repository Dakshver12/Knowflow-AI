"""Retrieval evaluation metrics: Recall@k, Precision@k, MRR, nDCG.

All functions operate on ranked lists of chunk IDs (integers).

Terminology used throughout
---------------------------
retrieved   : ordered list of chunk IDs returned by the retriever (rank 0 = best)
relevant    : set of chunk IDs that are considered ground-truth relevant for the query
k           : cut-off rank (we only look at the top-k retrieved results)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


# ------------------------------------------------------------------ #
# Per-query result container
# ------------------------------------------------------------------ #

@dataclass
class RetrievalResult:
    """Metrics for a single query."""
    query_id: str
    recall_at_k: dict[int, float] = field(default_factory=dict)
    precision_at_k: dict[int, float] = field(default_factory=dict)
    rr: float = 0.0          # reciprocal rank (for MRR aggregation)
    ndcg_at_k: dict[int, float] = field(default_factory=dict)
    retrieved_ids: list[int] = field(default_factory=list)
    relevant_ids: set[int] = field(default_factory=set)


@dataclass
class AggregateMetrics:
    """Macro-averaged metrics across all queries."""
    num_queries: int = 0
    recall_at_k: dict[int, float] = field(default_factory=dict)
    precision_at_k: dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    ndcg_at_k: dict[int, float] = field(default_factory=dict)

    def to_flat_dict(self) -> dict[str, float]:
        """Return a flat {metric_name: value} dict suitable for MLflow logging."""
        out: dict[str, float] = {"mrr": self.mrr, "num_queries": float(self.num_queries)}
        for k, v in self.recall_at_k.items():
            out[f"recall@{k}"] = v
        for k, v in self.precision_at_k.items():
            out[f"precision@{k}"] = v
        for k, v in self.ndcg_at_k.items():
            out[f"ndcg@{k}"] = v
        return out


# ------------------------------------------------------------------ #
# Per-query metric computation
# ------------------------------------------------------------------ #

def compute_recall_at_k(
    retrieved: list[int],
    relevant: set[int],
    k: int,
) -> float:
    """Fraction of relevant items found in the top-k retrieved results.

    Returns 0.0 when relevant is empty (avoid division by zero).
    """
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in retrieved[:k] if doc_id in relevant)
    return hits / len(relevant)


def compute_precision_at_k(
    retrieved: list[int],
    relevant: set[int],
    k: int,
) -> float:
    """Fraction of top-k retrieved results that are relevant."""
    if k == 0:
        return 0.0
    hits = sum(1 for doc_id in retrieved[:k] if doc_id in relevant)
    return hits / k


def compute_reciprocal_rank(
    retrieved: list[int],
    relevant: set[int],
) -> float:
    """1 / rank of the first relevant result. 0.0 if none found."""
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def compute_ndcg_at_k(
    retrieved: list[int],
    relevant: set[int],
    k: int,
) -> float:
    """Normalised Discounted Cumulative Gain at rank k.

    Uses binary relevance (1 if relevant, 0 otherwise).
    Returns 0.0 when relevant is empty.
    """
    if not relevant:
        return 0.0

    def dcg(ranked: list[int], cutoff: int) -> float:
        total = 0.0
        for i, doc_id in enumerate(ranked[:cutoff], start=1):
            rel = 1.0 if doc_id in relevant else 0.0
            total += rel / math.log2(i + 1)
        return total

    actual_dcg = dcg(retrieved, k)
    # Ideal DCG: place all relevant docs at the top
    ideal_ranked = list(relevant) + [d for d in retrieved if d not in relevant]
    ideal_dcg = dcg(ideal_ranked, k)

    if ideal_dcg == 0.0:
        return 0.0
    return actual_dcg / ideal_dcg


def evaluate_single(
    query_id: str,
    retrieved: list[int],
    relevant: set[int],
    k_values: list[int],
) -> RetrievalResult:
    """Compute all retrieval metrics for one query."""
    result = RetrievalResult(
        query_id=query_id,
        retrieved_ids=retrieved,
        relevant_ids=relevant,
        rr=compute_reciprocal_rank(retrieved, relevant),
    )
    for k in k_values:
        result.recall_at_k[k] = compute_recall_at_k(retrieved, relevant, k)
        result.precision_at_k[k] = compute_precision_at_k(retrieved, relevant, k)
        result.ndcg_at_k[k] = compute_ndcg_at_k(retrieved, relevant, k)
    return result


# ------------------------------------------------------------------ #
# Aggregation
# ------------------------------------------------------------------ #

def aggregate(results: list[RetrievalResult]) -> AggregateMetrics:
    """Macro-average per-query metrics into a single AggregateMetrics object."""
    if not results:
        return AggregateMetrics()

    n = len(results)
    k_values = list(results[0].recall_at_k.keys())

    agg = AggregateMetrics(num_queries=n)
    agg.mrr = sum(r.rr for r in results) / n

    for k in k_values:
        agg.recall_at_k[k] = sum(r.recall_at_k.get(k, 0.0) for r in results) / n
        agg.precision_at_k[k] = sum(r.precision_at_k.get(k, 0.0) for r in results) / n
        agg.ndcg_at_k[k] = sum(r.ndcg_at_k.get(k, 0.0) for r in results) / n

    return agg
