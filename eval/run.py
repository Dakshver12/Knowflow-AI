"""Main evaluation runner.

Usage
-----
    # from the repo root:
    python -m eval.run

    # dry-run (mock LLM, no API key required):
    python -m eval.run --dry-run

    # point at a custom dataset:
    python -m eval.run --dataset eval/dataset.jsonl --doc eval/sample_doc.md

    # skip groundedness scoring (faster):
    python -m eval.run --no-groundedness

The script:
  1. Loads the eval dataset (JSONL).
  2. Spins up an isolated in-memory SQLite DB + fresh FAISS/BM25 indexes.
  3. Ingests the sample document with the current (or overridden) pipeline config.
  4. Runs every question through the RAG pipeline and collects EvalResults.
  5. Computes retrieval metrics (Recall@k, Precision@k, MRR, nDCG@k).
  6. Computes groundedness / hallucination rate on answerable questions.
  7. Computes answer relevance and abstention accuracy.
  8. Logs everything to MLflow.
  9. Prints a results table and saves a JSON summary to eval/results/.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

# Force UTF-8 output on Windows so table characters don't crash
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]

# ── Make sure the backend package is importable when run from repo root ──────
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "backend"))

os.environ.setdefault("ANTHROPIC_API_KEY", "test-key")
os.environ.setdefault("DATA_DIR", "/tmp/rag_eval_data")
os.environ.setdefault("UPLOAD_DIR", "/tmp/rag_eval_data/uploads")
os.environ.setdefault("INDEX_DIR", "/tmp/rag_eval_data/index")
os.environ.setdefault("DB_URL", "sqlite:///:memory:")
os.environ.setdefault("FAISS_INDEX_TYPE", "flat")
os.environ.setdefault("HYBRID_RETRIEVAL", "true")
os.environ.setdefault("CACHE_ENABLED", "false")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Imports that need sys.path set first ─────────────────────────────────────
from app.core.settings import settings                          # noqa: E402
from app.db.models import Base                                  # noqa: E402
from app.db.session import init_db                             # noqa: E402
from app.evaluation.groundedness import evaluate_groundedness  # noqa: E402
from app.evaluation.metrics import (                           # noqa: E402
    AggregateMetrics, aggregate, evaluate_single,
)
from app.evaluation.pipeline import (                          # noqa: E402
    EvalResult, PipelineConfig, ingest_document, run_question,
)
from app.generation.citation_parser import is_refusal          # noqa: E402


# ------------------------------------------------------------------ #
# Dataset helpers
# ------------------------------------------------------------------ #

def load_dataset(path: Path) -> list[dict]:
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


# ------------------------------------------------------------------ #
# Mock LLM for dry-run
# ------------------------------------------------------------------ #

class MockLLM:
    """Returns deterministic answers without calling any API."""

    class _Resp:
        def __init__(self, text: str):
            self.text = text
            self.input_tokens = 10
            self.output_tokens = 20
            self.model = "mock"

    def complete(self, system: str, user: str) -> "_Resp":
        # Claim splitter call
        if "split" in system.lower() or "split" in user.lower()[:40]:
            return self._Resp("This is a factual claim from the answer.")
        # Judge call
        if "verif" in system.lower() or "supported" in system.lower():
            return self._Resp('{"supported": true, "explanation": "Claim is supported."}')
        # Query rewriter call
        if "reformulat" in system.lower():
            # Return the follow-up question verbatim
            lines = user.strip().splitlines()
            return self._Resp(lines[-1] if lines else user)
        # Normal RAG answer — cite [1] so citation parser has something to work with
        return self._Resp(
            "Based on the provided context, the answer is as follows. [1] "
            "This information comes directly from the document."
        )


# ------------------------------------------------------------------ #
# Isolated DB + index fixtures
# ------------------------------------------------------------------ #

def _make_isolated_env():
    """Create a fresh in-memory SQLite session + isolated FAISS/BM25 stores."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.retrieval.bm25_index import BM25Index
    from app.retrieval.vector_store import VectorStore

    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    session = Session()

    faiss_store = VectorStore()
    bm25_store = BM25Index()

    # Monkey-patch globals so pipeline.run_question uses our isolated stores
    import app.retrieval.vector_store as vs_mod
    import app.retrieval.bm25_index as bm25_mod
    import app.retrieval.hybrid as hybrid_mod
    import app.retrieval.retriever as retriever_mod

    vs_mod.vector_store = faiss_store
    bm25_mod.bm25_index = bm25_store
    hybrid_mod.vector_store = faiss_store
    hybrid_mod.bm25_index = bm25_store
    retriever_mod.vector_store = faiss_store

    return session, faiss_store, bm25_store


# ------------------------------------------------------------------ #
# Metric helpers
# ------------------------------------------------------------------ #

def _relevant_ids_for(item: dict, all_results: list[EvalResult]) -> set[int]:
    """
    Map a dataset item's source_chunk text to the DB chunk IDs that contain it.
    We consider a retrieved chunk relevant if its text contains the ground-truth
    source_chunk as a substring (handles chunking boundary differences).
    """
    source = item.get("source_chunk", "").strip().lower()
    if not source:
        return set()
    relevant: set[int] = set()
    # We need chunk texts — stored in the EvalResult for the matching question
    for result in all_results:
        if result.question_id == item["id"]:
            for cid, text in zip(result.retrieved_chunk_ids, result.retrieved_chunk_texts):
                if source[:60] in text.lower():
                    relevant.add(cid)
    return relevant


def _compute_abstention_accuracy(
    dataset: list[dict],
    results: list[EvalResult],
) -> dict[str, float]:
    """
    Abstention accuracy: did the system correctly refuse unanswerable questions?
    Also measures false-refusal rate on answerable questions.
    """
    result_map = {r.question_id: r for r in results}

    true_positives = 0   # unanswerable → correctly refused
    false_negatives = 0  # unanswerable → wrongly answered
    true_negatives = 0   # answerable → correctly answered (not refused)
    false_positives = 0  # answerable → wrongly refused

    for item in dataset:
        r = result_map.get(item["id"])
        if r is None:
            continue
        if not item["answerable"]:
            if r.is_refusal:
                true_positives += 1
            else:
                false_negatives += 1
        else:
            if r.is_refusal:
                false_positives += 1
            else:
                true_negatives += 1

    total_unanswerable = true_positives + false_negatives
    total_answerable = true_negatives + false_positives

    abstention_acc = true_positives / total_unanswerable if total_unanswerable else 0.0
    false_refusal = false_positives / total_answerable if total_answerable else 0.0

    return {
        "abstention_accuracy": abstention_acc,
        "false_refusal_rate": false_refusal,
        "correct_refusals": true_positives,
        "missed_refusals": false_negatives,
        "false_refusals": false_positives,
    }


# ------------------------------------------------------------------ #
# Results table printer
# ------------------------------------------------------------------ #

def _print_table(agg: AggregateMetrics, ground_metrics: dict, abstention: dict) -> None:
    sep = "-" * 52
    print(f"\n{'KnowFlow RAG -- Evaluation Results':^52}")
    print(sep)

    k_vals = sorted(agg.recall_at_k.keys())
    for k in k_vals:
        print(f"  Recall@{k:<4}    {agg.recall_at_k[k]:.4f}")
    for k in k_vals:
        print(f"  Precision@{k:<2}   {agg.precision_at_k[k]:.4f}")
    print(f"  MRR            {agg.mrr:.4f}")
    for k in k_vals:
        print(f"  nDCG@{k:<4}      {agg.ndcg_at_k[k]:.4f}")

    print(sep)
    print(f"  Groundedness   {ground_metrics.get('groundedness_score', 0.0):.4f}")
    print(f"  Hallucination  {ground_metrics.get('hallucination_rate', 0.0):.4f}")
    print(sep)
    print(f"  Abstention Acc {abstention['abstention_accuracy']:.4f}  "
          f"(correct refusals: {abstention['correct_refusals']}/{abstention['correct_refusals'] + abstention['missed_refusals']})")
    print(f"  False Refusal  {abstention['false_refusal_rate']:.4f}")
    print(sep)

# ------------------------------------------------------------------ #
# Main
# ------------------------------------------------------------------ #

def run(
    dataset_path: Path,
    doc_path: Path,
    cfg: PipelineConfig,
    dry_run: bool = False,
    skip_groundedness: bool = False,
    mlflow_run_name: str = "eval",
) -> dict[str, Any]:
    logger.info("Loading dataset from %s", dataset_path)
    dataset = load_dataset(dataset_path)
    logger.info("Dataset: %d questions (%d answerable, %d unanswerable)",
                len(dataset),
                sum(1 for d in dataset if d["answerable"]),
                sum(1 for d in dataset if not d["answerable"]))

    # ── Environment ──────────────────────────────────────────────────
    session, faiss_store, bm25_store = _make_isolated_env()
    llm = MockLLM() if dry_run else _get_real_llm()

    # ── Ingest document ──────────────────────────────────────────────
    logger.info("Ingesting document: %s", doc_path.name)
    settings.ensure_dirs()
    ingest_document(doc_path, session, cfg, faiss_store, bm25_store)

    # ── Run all questions ─────────────────────────────────────────────
    logger.info("Running %d questions through RAG pipeline…", len(dataset))
    t_start = time.monotonic()
    eval_results: list[EvalResult] = []
    for item in dataset:
        result = run_question(
            question_id=item["id"],
            question=item["question"],
            db_session=session,
            cfg=cfg,
            llm=llm,
            faiss_store=faiss_store,
            bm25_store=bm25_store,
        )
        eval_results.append(result)
        status = "REFUSAL" if result.is_refusal else f"{len(result.retrieved_chunk_ids)} chunks"
        logger.info("  [%s] %s → %s", item["id"], item["question"][:55], status)

    total_latency = int((time.monotonic() - t_start) * 1000)

    # ── Retrieval metrics (answerable only) ───────────────────────────
    k_values = [int(k) for k in settings.eval_top_k_values.split(",")]
    per_query_results = []
    result_map = {r.question_id: r for r in eval_results}

    for item in dataset:
        if not item["answerable"]:
            continue
        r = result_map[item["id"]]
        source_text = item.get("source_chunk", "").strip().lower()
        # A chunk is relevant if its text contains the source snippet
        relevant_ids: set[int] = set()
        for cid, text in zip(r.retrieved_chunk_ids, r.retrieved_chunk_texts):
            if source_text and source_text[:60] in text.lower():
                relevant_ids.add(cid)
        per_query_results.append(
            evaluate_single(item["id"], r.retrieved_chunk_ids, relevant_ids, k_values)
        )

    agg = aggregate(per_query_results)

    # ── Groundedness ─────────────────────────────────────────────────
    ground_metrics: dict[str, float] = {
        "groundedness_score": 0.0,
        "hallucination_rate": 0.0,
    }
    if not skip_groundedness:
        logger.info("Evaluating groundedness on answerable questions…")
        g_scores: list[float] = []
        h_rates: list[float] = []
        for item in dataset:
            if not item["answerable"]:
                continue
            r = result_map[item["id"]]
            context = "\n\n".join(r.retrieved_chunk_texts)
            g = evaluate_groundedness(r.answer, context, llm)
            if not g.skipped:
                g_scores.append(g.groundedness_score)
                h_rates.append(g.hallucination_rate)
        if g_scores:
            ground_metrics["groundedness_score"] = sum(g_scores) / len(g_scores)
            ground_metrics["hallucination_rate"] = sum(h_rates) / len(h_rates)

    # ── Abstention accuracy ───────────────────────────────────────────
    abstention = _compute_abstention_accuracy(dataset, eval_results)

    # ── Token / latency summary ───────────────────────────────────────
    total_input_tokens = sum(r.input_tokens for r in eval_results)
    total_output_tokens = sum(r.output_tokens for r in eval_results)
    avg_latency = total_latency / len(eval_results) if eval_results else 0

    # ── Print table ───────────────────────────────────────────────────
    _print_table(agg, ground_metrics, abstention)
    print(f"\n  Total latency : {total_latency}ms  |  Avg/question: {avg_latency:.0f}ms")
    print(f"  Tokens in/out : {total_input_tokens} / {total_output_tokens}\n")

    # ── Build summary dict ────────────────────────────────────────────
    summary: dict[str, Any] = {
        "dry_run": dry_run,
        "config": {
            "chunk_size": cfg.chunk_size,
            "chunk_overlap": cfg.chunk_overlap,
            "hybrid_retrieval": cfg.hybrid_retrieval,
            "reranker_enabled": cfg.reranker_enabled,
            "retrieval_top_k": cfg.retrieval_top_k,
            "embedding_model": cfg.embedding_model,
        },
        "retrieval": agg.to_flat_dict(),
        "groundedness": ground_metrics,
        "abstention": abstention,
        "tokens": {
            "total_input": total_input_tokens,
            "total_output": total_output_tokens,
        },
        "latency_ms": {"total": total_latency, "avg_per_question": avg_latency},
    }

    # ── MLflow logging ────────────────────────────────────────────────
    _log_to_mlflow(summary, mlflow_run_name, dry_run)

    # ── Save JSON ─────────────────────────────────────────────────────
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = results_dir / f"run_{ts}_{mlflow_run_name}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Results saved to %s", out_path)

    return summary


def _get_real_llm():
    from app.generation.llm import get_llm
    return get_llm()


def _log_to_mlflow(summary: dict, run_name: str, dry_run: bool) -> None:
    try:
        import mlflow  # type: ignore[import]
    except ImportError:
        logger.warning("mlflow not installed — skipping MLflow logging")
        return

    # MLflow ≥ 2.x deprecated the file-store backend; use SQLite instead.
    mlflow_db = Path(__file__).parent / "mlruns" / "mlflow.db"
    mlflow_db.parent.mkdir(parents=True, exist_ok=True)
    mlflow_uri = f"sqlite:///{mlflow_db}"
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    with mlflow.start_run(run_name=run_name):
        cfg = summary["config"]
        mlflow.log_params({
            "chunk_size": cfg["chunk_size"],
            "chunk_overlap": cfg["chunk_overlap"],
            "hybrid_retrieval": cfg["hybrid_retrieval"],
            "reranker_enabled": cfg["reranker_enabled"],
            "retrieval_top_k": cfg["retrieval_top_k"],
            "embedding_model": cfg["embedding_model"],
            "dry_run": dry_run,
        })

        flat_metrics: dict[str, float] = {}
        flat_metrics.update(summary["retrieval"])
        flat_metrics.update(summary["groundedness"])
        flat_metrics["abstention_accuracy"] = summary["abstention"]["abstention_accuracy"]
        flat_metrics["false_refusal_rate"] = summary["abstention"]["false_refusal_rate"]
        flat_metrics["avg_latency_ms"] = summary["latency_ms"]["avg_per_question"]

        mlflow.log_metrics({
            k.replace("@", "_at_"): float(v)
            for k, v in flat_metrics.items()
        })
        logger.info("Logged run '%s' to MLflow", run_name)


# ------------------------------------------------------------------ #
# CLI entry point
# ------------------------------------------------------------------ #

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="KnowFlow RAG Evaluation Runner")
    p.add_argument("--dataset", type=Path,
                   default=Path(__file__).parent / "dataset.jsonl")
    p.add_argument("--doc", type=Path,
                   default=Path(__file__).parent / "sample_doc.md")
    p.add_argument("--dry-run", action="store_true",
                   help="Use mock LLM — no API key required")
    p.add_argument("--no-groundedness", action="store_true",
                   help="Skip groundedness evaluation (faster)")
    p.add_argument("--chunk-size", type=int, default=512)
    p.add_argument("--chunk-overlap", type=int, default=64)
    p.add_argument("--hybrid", action="store_true", default=True)
    p.add_argument("--no-hybrid", dest="hybrid", action="store_false")
    p.add_argument("--reranker", action="store_true", default=False)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--run-name", type=str, default="eval")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    cfg = PipelineConfig(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        hybrid_retrieval=args.hybrid,
        reranker_enabled=args.reranker,
        retrieval_top_k=args.top_k,
    )
    run(
        dataset_path=args.dataset,
        doc_path=args.doc,
        cfg=cfg,
        dry_run=args.dry_run,
        skip_groundedness=args.no_groundedness,
        mlflow_run_name=args.run_name,
    )
