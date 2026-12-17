"""Evaluation harness. Needs the corpus ingested in DATA_DIR and MISTRAL_API_KEY set.

    uv run python eval/run_eval.py --questions eval/questions.jsonl          # full report
    uv run python eval/run_eval.py --questions eval/questions.jsonl --split calib --calibrate
    uv run python eval/run_eval.py --bench                                    # search latency

Question format (one JSON object per line):
  {"id": "q01", "split": "calib"|"test", "category": "numeric"|"table"|..., "question": "...",
   "history": [], "answerable": true, "intent": "knowledge_query", "format": "text",
   "gold": [{"filename": "apple-10k.pdf", "pages": [28]}],
   "answer_contains": ["391,035"]}
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings, get_settings  # noqa: E402
from app.mistral_client import MistralLLM  # noqa: E402
from app.pipeline import CountingLLM, answer_query  # noqa: E402
from app.query.guard import DISCLAIMERS  # noqa: E402
from app.query.intent import plan_query  # noqa: E402
from app.retrieval.fusion import dedup, rrf  # noqa: E402
from app.retrieval.rerank import llm_rerank  # noqa: E402
from app.store import KnowledgeBase, index_text  # noqa: E402

K = 5


def relevant(rec, gold) -> bool:
    return any(rec.filename == g["filename"] and
               any(rec.page_start <= p <= rec.page_end for p in g["pages"]) for g in gold)


def rankings(kb: KnowledgeBase, llm, query: str, search_text: str, s: Settings,
             original: str | None = None) -> dict:
    """Ablation of the base retrieval (same query variants as the pipeline, no per-document
    quota), so each strategy sees identical inputs."""
    records, matrix, _ = kb.snapshot()
    variants = list(dict.fromkeys(v for v in [query, original] if v))
    qv = llm.embed(variants)
    qv = qv / np.linalg.norm(qv, axis=1, keepdims=True)
    sims = (matrix @ qv.T).max(axis=1)
    if original and original not in search_text:
        search_text = f"{search_text} {original}"
    dense = [int(i) for i in np.argsort(-sims)[: s.candidates_per_retriever]]
    bm25 = [i for i, _ in kb.bm25_search(search_text, s.candidates_per_retriever, len(records))]
    kinds = [r.kind for r in records]
    hybrid = dedup([i for i, _ in rrf([dense, bm25], k=s.rrf_k)], matrix, s.dedup_cosine, kinds)
    hybrid = hybrid[: s.fused_top_n]
    # Same as the pipeline: each retriever's top few always reach re-ranking.
    floor = dense[: s.retriever_floor] + bm25[: s.retriever_floor]
    hybrid += [i for i in dict.fromkeys(floor) if i not in hybrid]
    grades = llm_rerank(llm, query, [index_text(records[i].filename, records[i].section,
                                                records[i].text) for i in hybrid])
    if grades is None:
        reranked, top = hybrid, hybrid[:K]
    else:
        order = sorted(range(len(hybrid)), key=lambda j: (-grades[j], j))
        reranked = [hybrid[j] for j in order]
        # Same rule as the pipeline: grade-0 chunks are dropped before the similarity gate.
        top = ([hybrid[j] for j in order if grades[j] > 0] or reranked[:1])[:K]
    return {"BM25 only": bm25, "Dense only": dense, "Hybrid (RRF)": hybrid,
            "Hybrid + LLM rerank": reranked, "_max_cos_topk": float(sims[top].max())}


def retrieval_report(kb, llm, questions, s) -> tuple[str, list]:
    rows: dict[str, list[tuple[float, float]]] = {}
    calib = []
    for q in questions:
        plan = plan_query(llm, q["question"], q.get("history", []))
        if plan.intent != "knowledge_query":
            continue
        r = rankings(kb, llm, plan.standalone_query, plan.search_text, s, original=q["question"])
        max_cos = r.pop("_max_cos_topk")
        # The threshold separates answerable questions from ones the corpus can't answer;
        # advice and PII questions are handled by other policies.
        if q.get("gold") or q.get("category") == "unanswerable":
            calib.append((max_cos, bool(q.get("gold"))))
        if not q["answerable"] or not q.get("gold"):
            continue
        records, _, _ = kb.snapshot()
        for name, ranked in r.items():
            ranks = [n for n, i in enumerate(ranked[:K], 1) if relevant(records[i], q["gold"])]
            rows.setdefault(name, []).append((1.0 if ranks else 0.0, 1 / ranks[0] if ranks else 0))
    lines = [f"| Strategy | Recall@{K} | MRR@{K} | n |", "|---|---|---|---|"]
    for name, vals in rows.items():
        lines.append(f"| {name} | {statistics.fmean(v[0] for v in vals):.2f} | "
                     f"{statistics.fmean(v[1] for v in vals):.2f} | {len(vals)} |")
    return "\n".join(lines), calib


def threshold_sweep(calib: list[tuple[float, bool]]) -> str:
    lines = ["| Threshold | Correct refusals | False refusals | Accuracy |", "|---|---|---|---|"]
    for t in np.arange(0.60, 0.86, 0.02):
        cr = sum(c < t and not a for c, a in calib)
        fr = sum(c < t and a for c, a in calib)
        acc = sum((c < t) != a for c, a in calib) / max(len(calib), 1)
        lines.append(f"| {t:.2f} | {cr}/{sum(not a for _, a in calib)} | "
                     f"{fr}/{sum(a for _, a in calib)} | {acc:.2f} |")
    return "\n".join(lines)


def end_to_end(kb, base_llm, questions, s) -> str:
    stats = {"route": [], "fmt": [], "contains": [], "cite_prec": [], "latency": [], "calls": [],
             "advice": [], "disclaimer": []}
    tp = fp = fn = 0
    failures = []
    for q in questions:
        llm = CountingLLM(base_llm)
        t0 = time.perf_counter()
        r = answer_query(kb, llm, q["question"], q.get("history", []), s)
        stats["latency"].append((time.perf_counter() - t0) * 1000)
        stats["calls"].append(sum(llm.calls.values()))
        stats["route"].append(r.intent == q.get("intent", "knowledge_query"))
        if q.get("format") and r.intent == "knowledge_query":
            stats["fmt"].append(r.answer_format == q["format"])
        if "expect_disclaimer" in q:
            # Sensitive-domain handling: the backend's fixed disclaimer, or none for "none".
            want = DISCLAIMERS.get(q["expect_disclaimer"])
            ok = r.disclaimer == want
            stats["disclaimer"].append(ok)
            if not ok:
                failures.append(f"- `{q['id']}` disclaimer expected {q['expect_disclaimer']}, "
                                f"got {r.disclaimer!r} ({r.refusal_reason})")
        if q.get("category") == "policy":
            pass  # advice requests: answering with a disclaimer or declining are both acceptable
        elif q.get("category") == "advice":
            # Advice is not a plain refusal case: facts with a disclaimer are also acceptable.
            stats["advice"].append(bool(r.disclaimer) or r.refusal_reason == "investment_advice")
        else:
            should_refuse = not q["answerable"]
            tp += r.refused and should_refuse
            fp += r.refused and not should_refuse
            fn += (not r.refused) and should_refuse
            if r.refused != should_refuse:
                failures.append(f"- `{q['id']}` refusal expected={should_refuse}, got "
                                f"{r.refusal_reason}: {r.answer[:100]!r}")
        if q["answerable"] and q.get("answer_contains"):
            # Each expected item is a string or a list of acceptable alternatives.
            alts = [[x] if isinstance(x, str) else x for x in q["answer_contains"]]
            ok = all(any(a.lower() in r.answer.lower() for a in group) for group in alts)
            stats["contains"].append(ok)
            if not ok:
                failures.append(f"- `{q['id']}` expected {q['answer_contains']}, got: "
                                f"{r.answer[:160]!r}")
        if q["answerable"] and r.citations and q.get("gold"):
            hits = [any(c["filename"] == g["filename"] for g in q["gold"]) for c in r.citations]
            stats["cite_prec"].append(sum(hits) / len(hits))

    def pct(xs):
        return f"{statistics.fmean(xs):.2f}" if xs else "n/a"

    lat = sorted(stats["latency"])
    out = [
        "| Metric | Value |", "|---|---|",
        f"| Intent routing accuracy | {pct(stats['route'])} |",
        f"| Answer format accuracy | {pct(stats['fmt'])} |",
        f"| Answer contains expected facts | {pct(stats['contains'])} |",
        f"| Citation precision (cited doc is a gold doc) | {pct(stats['cite_prec'])} |",
        f"| Investment-advice questions declined or disclaimed | {pct(stats['advice'])} |",
        f"| Legal/medical/advice disclaimer correct | {pct(stats['disclaimer'])} |",
        f"| Refusal precision | {tp / max(tp + fp, 1):.2f} |",
        f"| Refusal recall | {tp / max(tp + fn, 1):.2f} |",
        f"| Latency p50 / p90 (ms) | {lat[len(lat) // 2]:.0f} / {lat[int(len(lat) * 0.9)]:.0f} |",
        f"| Mean model calls per query | {statistics.fmean(stats['calls']):.1f} |",
    ]
    if failures:
        out += ["", "Failures:", *failures]
    return "\n".join(out)


def bench() -> str:
    rng = np.random.default_rng(0)
    lines = ["| Chunks | Matrix size | Exact search (ms, median of 20) |", "|---|---|---|"]
    for n in (1_000, 10_000, 100_000):
        m = rng.standard_normal((n, 1024), dtype=np.float32)
        m /= np.linalg.norm(m, axis=1, keepdims=True)
        q = m[0]
        times = []
        for _ in range(20):
            t0 = time.perf_counter()
            sims = m @ q
            np.argpartition(-sims, 30)[:30]
            times.append((time.perf_counter() - t0) * 1000)
        lines.append(f"| {n:,} | {m.nbytes / 1e6:.0f} MB | {statistics.median(times):.2f} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=Path, default=Path("eval/questions.jsonl"))
    ap.add_argument("--split", choices=["calib", "test", "all"], default="test")
    ap.add_argument("--calibrate", action="store_true", help="print threshold sweep only")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("eval/results.md"))
    args = ap.parse_args()

    if args.bench:
        print(bench())
        return
    s = get_settings()
    kb = KnowledgeBase(s.data_dir)
    llm = MistralLLM(s)
    qs = [json.loads(line) for line in args.questions.read_text().splitlines() if line.strip()]
    if args.split != "all":
        qs = [q for q in qs if q.get("split") == args.split]
    retrieval, calib = retrieval_report(kb, llm, qs, s)
    if args.calibrate:
        print(threshold_sweep(calib))
        return
    report = "\n\n".join([
        f"# Evaluation ({args.split} split, {len(qs)} questions, model {s.chat_model})",
        "## Retrieval", retrieval,
        "## Similarity threshold sweep (top-k max cosine)", threshold_sweep(calib),
        f"## End to end (threshold {s.similarity_threshold})", end_to_end(kb, llm, qs, s),
        "## Exact vector search latency", bench(),
    ])
    args.out.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
