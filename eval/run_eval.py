"""CacheQ offline evaluation: retrieval quality + semantic-cache threshold sweep.

Run from the project root:
    python eval/run_eval.py
Outputs:
    eval/results.csv           one row per cache threshold (+ a retrieval summary row)
    eval/results_summary.json  machine-readable summary

Everything is measured by actually running the local pipeline (no LLM API key,
extractive fallback mode). Numbers are written to README only from this output.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.cache import SemanticCache  # noqa: E402
from rag.corpus import load_chunks, chunk_stats  # noqa: E402
from rag.generate import Answerer, AnswerResult  # noqa: E402
from rag.retrieve import Retriever  # noqa: E402


def load_goldenset(path: Path) -> list[dict]:
    items = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def source_satisfies(source, accept_sources: list[dict]) -> bool:
    """True if a cited source chunk matches one of the golden item's accepted evidence passages."""
    if source is None:
        return False
    for a in accept_sources:
        if source.doc_id != a["doc_id"]:
            continue
        if a.get("page") is not None and source.page != a["page"]:
            continue
        text = source.text or ""
        if any(k in text for k in a.get("keywords", [])):
            return True
    return False


def response_is_correct(item: dict, response: AnswerResult) -> bool:
    """Is the answer grounded in evidence that actually answers this question?

    For answerable items: the response must not abstain and at least one of its
    cited sources (the top-k evidence cards shown to the user) must match an
    accepted evidence passage for the golden item. For unanswerable items: the
    response must be an abstention.
    """
    if not item["answerable"]:
        return response.mode == "abstain"
    if response.mode == "abstain" or not response.sources:
        return False
    return any(source_satisfies(s, item["accept_sources"]) for s in response.sources)


def evaluate_retrieval(items: list[dict], retriever: Retriever, answerer: Answerer, top_k: int = 3) -> dict:
    n_ans = sum(1 for it in items if it["answerable"])
    n_unans = sum(1 for it in items if not it["answerable"])
    hit1 = hit3 = 0
    abstain_correct = 0
    answer_correct = 0
    latencies = []
    per_item = []
    for it in items:
        hits = retriever.search(it["question"], top_k=top_k)
        t0 = time.perf_counter()
        ans = answerer.answer(it["question"], top_k=top_k)
        lat = (time.perf_counter() - t0) * 1000
        latencies.append(lat)
        if it["answerable"]:
            h1 = source_satisfies(hits[0].chunk, it["accept_sources"]) if hits else False
            h3 = any(source_satisfies(h.chunk, it["accept_sources"]) for h in hits)
            hit1 += int(h1)
            hit3 += int(h3)
            answer_correct += int(response_is_correct(it, ans))
            per_item.append(
                {
                    "id": it["id"],
                    "kind": it["kind"],
                    "question": it["question"],
                    "answerable": True,
                    "top_chunk": hits[0].chunk.chunk_id if hits else None,
                    "top_citation": hits[0].chunk.citation if hits else None,
                    "top_score": round(float(hits[0].score), 4) if hits else 0.0,
                    "hit_at_1": h1,
                    "hit_at_3": h3,
                    "answer_mode": ans.mode,
                }
            )
        else:
            ok = ans.mode == "abstain"
            abstain_correct += int(ok)
            answer_correct += int(ok)
            per_item.append(
                {
                    "id": it["id"],
                    "kind": it["kind"],
                    "question": it["question"],
                    "answerable": False,
                    "top_chunk": hits[0].chunk.chunk_id if hits else None,
                    "top_citation": hits[0].chunk.citation if hits else None,
                    "top_score": round(float(hits[0].score), 4) if hits else 0.0,
                    "hit_at_1": None,
                    "hit_at_3": None,
                    "answer_mode": ans.mode,
                }
            )
    latencies.sort()
    return {
        "n_questions": len(items),
        "n_answerable": n_ans,
        "n_unanswerable": n_unans,
        "hit_at_1": round(hit1 / n_ans, 4) if n_ans else 0.0,
        "hit_at_3": round(hit3 / n_ans, 4) if n_ans else 0.0,
        "hit_at_1_count": hit1,
        "hit_at_3_count": hit3,
        "abstention_accuracy": round(abstain_correct / n_unans, 4) if n_unans else 0.0,
        "abstention_correct": abstain_correct,
        "answer_evidence_accuracy": round(answer_correct / len(items), 4) if items else 0.0,
        "answer_evidence_correct": answer_correct,
        "avg_retrieval_answer_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "p50_retrieval_answer_ms": round(latencies[len(latencies) // 2], 2) if latencies else 0.0,
        "per_item": per_item,
    }


def simulate_cache(items: list[dict], embedder, answerer: Answerer, threshold: float, top_k: int = 3) -> dict:
    cache = SemanticCache(embedder, threshold=threshold)
    q_to_cluster = {it["question"]: it["cluster"] for it in items}
    hit_lat, miss_lat, total_lat = [], [], []
    hits = wrong = cross_intent = 0
    answers = 0
    abstain_ok = 0
    abstain_total = 0
    detail = []
    for it in items:
        q = it["question"]
        look = cache.lookup(q)
        cross = False
        if look.hit:
            resp: AnswerResult = look.entry.response
            latency = look.latency_ms
            hit_lat.append(latency)
            hits += 1
            ok = response_is_correct(it, resp)
            if look.matched_query is not None and q_to_cluster.get(look.matched_query) != it["cluster"]:
                cross = True
                cross_intent += 1
            # Wrong cache reuse = the cached answer came from a different question
            # intent, or its evidence no longer supports the current question.
            if cross or not ok:
                wrong += 1
        else:
            resp = answerer.answer(q, top_k=top_k)
            latency = resp.latency_ms + look.latency_ms
            miss_lat.append(latency)
            cache.store(q, resp)
        total_lat.append(latency)
        if it["answerable"]:
            answers += 1
        else:
            abstain_total += 1
            abstain_ok += int(resp.mode == "abstain")
        detail.append(
            {
                "id": it["id"],
                "cluster": it["cluster"],
                "hit": look.hit,
                "similarity": round(look.similarity, 4),
                "matched_query": look.matched_query,
                "cross_intent": cross,
                "correct": ok if look.hit else None,
                "mode": resp.mode,
            }
        )
    return {
        "threshold": threshold,
        "cache_hits": hits,
        "cache_hit_rate": round(hits / len(items), 4) if items else 0.0,
        "wrong_cache_hits": wrong,
        "wrong_cache_rate": round(wrong / hits, 4) if hits else 0.0,
        "cross_intent_hits": cross_intent,
        "correct_cache_hits": hits - wrong,
        "saved_llm_calls": hits,
        "avg_response_ms": round(sum(total_lat) / len(total_lat), 2) if total_lat else 0.0,
        "avg_hit_ms": round(sum(hit_lat) / len(hit_lat), 2) if hit_lat else 0.0,
        "avg_miss_ms": round(sum(miss_lat) / len(miss_lat), 2) if miss_lat else 0.0,
        "abstention_accuracy": round(abstain_ok / abstain_total, 4) if abstain_total else 0.0,
        "detail": detail,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--thresholds", default="0.55,0.65,0.75,0.85,0.95")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "eval" / "results.csv"))
    args = ap.parse_args()
    thresholds = [float(x) for x in args.thresholds.split(",") if x.strip()]

    chunks = load_chunks()
    retriever = Retriever(chunks)
    # No LLM key here on purpose: evaluation measures the key-free fallback path.
    answerer = Answerer(retriever, gemini_api_key="")
    items = load_goldenset(ROOT / "eval" / "goldenset.jsonl")

    ret_metrics = evaluate_retrieval(items, retriever, answerer, top_k=args.top_k)
    rows = []
    for th in thresholds:
        sim = simulate_cache(items, retriever.embedder, answerer, th, top_k=args.top_k)
        rows.append(
            {
                "threshold": th,
                "n_questions": len(items),
                "cache_hits": sim["cache_hits"],
                "cache_hit_rate": sim["cache_hit_rate"],
                "correct_cache_hits": sim["correct_cache_hits"],
                "wrong_cache_hits": sim["wrong_cache_hits"],
                "wrong_cache_rate": sim["wrong_cache_rate"],
                "cross_intent_hits": sim["cross_intent_hits"],
                "saved_llm_calls": sim["saved_llm_calls"],
                "avg_response_ms": sim["avg_response_ms"],
                "avg_hit_ms": sim["avg_hit_ms"],
                "avg_miss_ms": sim["avg_miss_ms"],
                "abstention_accuracy": sim["abstention_accuracy"],
                "hit_at_1": ret_metrics["hit_at_1"],
                "hit_at_3": ret_metrics["hit_at_3"],
                "detail": sim["detail"],
            }
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "threshold",
        "n_questions",
        "hit_at_1",
        "hit_at_3",
        "cache_hits",
        "cache_hit_rate",
        "correct_cache_hits",
        "wrong_cache_hits",
        "wrong_cache_rate",
        "cross_intent_hits",
        "saved_llm_calls",
        "avg_response_ms",
        "avg_hit_ms",
        "avg_miss_ms",
        "abstention_accuracy",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fieldnames})

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "corpus": chunk_stats(chunks),
        "embedder": retriever.embedder.fit_stats(),
        "goldenset": {
            "n_questions": len(items),
            "n_answerable": ret_metrics["n_answerable"],
            "n_unanswerable": ret_metrics["n_unanswerable"],
        },
        "retrieval": {k: v for k, v in ret_metrics.items() if k != "per_item"},
        "retrieval_items": ret_metrics["per_item"],
        "cache_sweep": [{k: v for k, v in r.items() if k != "detail"} for r in rows],
        "cache_sweep_detail": {str(r["threshold"]): r["detail"] for r in rows},
    }
    (ROOT / "eval" / "results_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Console summary (markdown)
    print("=== CacheQ evaluation (no LLM key, extractive fallback) ===")
    c = summary["corpus"]
    print(f"chunks={c['n_chunks']} {c['by_doc']} avg_chars={c['avg_chars']} | embedder={summary['embedder']}")
    print(f"goldenset: {len(items)} questions ({ret_metrics['n_answerable']} answerable, {ret_metrics['n_unanswerable']} unanswerable)")
    print(f"retrieval: Hit@1={ret_metrics['hit_at_1']:.3f} ({ret_metrics['hit_at_1_count']}/{ret_metrics['n_answerable']})  "
          f"Hit@3={ret_metrics['hit_at_3']:.3f} ({ret_metrics['hit_at_3_count']}/{ret_metrics['n_answerable']})  "
          f"answer_evidence={ret_metrics['answer_evidence_accuracy']:.3f} ({ret_metrics['answer_evidence_correct']}/{len(items)})  "
          f"abstention={ret_metrics['abstention_accuracy']:.3f} ({ret_metrics['abstention_correct']}/{ret_metrics['n_unanswerable']})  "
          f"avg_answer_ms={ret_metrics['avg_retrieval_answer_ms']}")
    print()
    print("| threshold | hits | hit_rate | wrong_cache | cross_intent | saved_calls | avg_ms | hit_ms | miss_ms | abstention |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['threshold']:.2f} | {r['cache_hits']} | {r['cache_hit_rate']:.3f} | {r['wrong_cache_hits']} | {r['cross_intent_hits']} | "
            f"{r['saved_llm_calls']} | {r['avg_response_ms']:.1f} | {r['avg_hit_ms']:.2f} | {r['avg_miss_ms']:.1f} | {r['abstention_accuracy']:.3f} |"
        )
    print(f"\nwrote {out_path} and eval/results_summary.json")


if __name__ == "__main__":
    main()
