"""Compare chunk RAG, HyperNepaliRAG and hybrid retrieval on HyperNepaliQA.

This produces the results chapter tables.

    # offline (no Ollama needed): TF-IDF embeddings, retrieval metrics only
    python evaluation/run_comparison.py --backend tfidf --rebuild --ablation

    # with Ollama: real embeddings + LLM answers
    python evaluation/run_comparison.py --backend ollama --model bge-m3 --rebuild --with-llm

Outputs go to evaluation/results/<name>/:
    results.md          tables ready to paste into the thesis
    summary.json        every number in the tables
    per_question.jsonl  what each mode retrieved for each question
    results.csv         one row per (mode, k, question) for your own analysis
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from typing import Dict, List

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from backend.config import settings  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    contains_answer, mean, normalize_text, paired_bootstrap, retrieval_scores, token_f1,
)

RET_METRICS = ["evidence_recall", "full_support", "hit", "mrr", "ndcg", "answer_in_context"]
LABELS = {
    "chunk": "Chunk RAG (baseline)",
    "hypergraph": "HyperNepaliRAG",
    "hybrid": "Hybrid (RRF)",
    "hypergraph_noexp": "Hypergraph − expansion",
    "hypergraph_noent": "Hypergraph − entity seeds",
    "no_rag": "LLM only (no retrieval)",
}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="evaluation/datasets/nepali_qa.json")
    ap.add_argument("--modes", default="chunk,hypergraph,hybrid")
    ap.add_argument("--ablation", action="store_true", help="also run hypergraph_noexp and hypergraph_noent")
    ap.add_argument("--ks", default="1,3,5", help="cut-offs for retrieval metrics")
    ap.add_argument("--main-k", type=int, default=None, help="k used for breakdown tables (default: largest k)")
    ap.add_argument("--backend", choices=["ollama", "tfidf"])
    ap.add_argument("--model", help="Ollama embedding model, e.g. bge-m3")
    ap.add_argument("--extractor", choices=["gazetteer", "llm", "hybrid"])
    ap.add_argument("--rebuild", action="store_true", help="rebuild index from data/corpus first")
    ap.add_argument("--with-llm", action="store_true", help="also generate answers with the Ollama chat model")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (quick test)")
    ap.add_argument("--name", default=None, help="results folder name")
    return ap.parse_args()


def apply_overrides(args) -> None:
    for attr, val in (("embedding_backend", args.backend), ("rag_embedding_model", args.model),
                      ("entity_extractor", args.extractor)):
        if val:
            object.__setattr__(settings, attr, val)


def validate(dataset: List[Dict], metadata: List[Dict]) -> List[str]:
    """Every evidence sentence must exist in the indexed passages, and the
    answer must appear in at least one evidence passage."""
    texts = [normalize_text(c["text"]) for c in metadata]
    problems = []
    for q in dataset:
        ev_chunks = []
        for e in q["evidence"]:
            hits = [t for t in texts if normalize_text(e) in t]
            if not hits:
                problems.append(f"{q['id']}: evidence not in corpus: {e}")
            ev_chunks += hits
        if ev_chunks and not contains_answer(" ".join(ev_chunks), [q["answer"], *q["aliases"]]):
            problems.append(f"{q['id']}: answer '{q['answer']}' not in its evidence passages")
    return problems


def generate_answer(question: str, passages: List[Dict]) -> str:
    from backend import llm
    from backend.services import rag_service
    from backend.services.chat_service import build_augmented_message

    context = rag_service.format_context_for_prompt(passages)
    return llm.get_chat_response(history=[], user_message=build_augmented_message(question, context), language="ne")


def fmt(x: float) -> str:
    return f"{x:.3f}"


def main() -> None:
    args = parse_args()
    apply_overrides(args)

    from backend.services import hybrid_retrieval, rag_service

    if args.rebuild:
        import subprocess
        cmd = [sys.executable, "scripts/build_index.py", "--backend", settings.embedding_backend]
        if settings.embedding_backend == "ollama":
            cmd += ["--model", settings.rag_embedding_model]
        cmd += ["--extractor", settings.entity_extractor]
        print("Rebuilding index:", " ".join(cmd))
        subprocess.run(cmd, check=True)
        from backend.services import embeddings
        embeddings.reset_cache()

    with open(args.dataset, encoding="utf-8") as f:
        ds = json.load(f)
    questions = ds["questions"][: args.limit or None]

    metadata = rag_service._load_metadata()
    if not metadata:
        sys.exit("No index found. Run: python scripts/build_index.py (or pass --rebuild)")
    problems = validate(questions, metadata)
    if problems:
        print("Dataset problems:\n  " + "\n  ".join(problems))
        sys.exit(1)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if args.ablation:
        modes += [m for m in hybrid_retrieval.ABLATION_MODES if m not in modes]
    ks = sorted(int(k) for k in args.ks.split(","))
    main_k = args.main_k or ks[-1]
    if main_k not in ks:
        ks.append(main_k)
        ks.sort()

    graph = hybrid_retrieval.load_graph()
    setup = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "embedding_backend": settings.embedding_backend,
        "embedding_model": settings.rag_embedding_model if settings.embedding_backend == "ollama" else "char 2-4-gram TF-IDF (hashed)",
        "entity_extractor": settings.entity_extractor,
        "chat_model": settings.ollama_model if args.with_llm else None,
        "documents": len(rag_service.get_indexed_documents()),
        "chunks": len(metadata),
        "hypergraph": {k: v for k, v in graph.stats().items() if k in ("nodes", "hyperedges", "avg_entities_per_edge")},
        "expand_limit": settings.hypergraph_expand_limit,
        "expand_hops": settings.hypergraph_expand_hops,
        "questions": len(questions),
        "by_type": {t: sum(1 for q in questions if q["type"] == t and q["lang"] == "ne") for t in ("single", "multi")},
        "english": sum(1 for q in questions if q["lang"] == "en"),
        "ks": ks,
        "main_k": main_k,
    }
    print(json.dumps(setup, ensure_ascii=False, indent=2))

    # ── Retrieval ──────────────────────────────────────────────────────────
    rows = []          # one per (mode, k, question)
    per_question = []  # main_k details
    latency = defaultdict(list)
    for mode in modes:
        print(f"\n▶ {mode}")
        for q in questions:
            answers = [q["answer"], *q["aliases"]]
            t0 = time.perf_counter()
            ranked = hybrid_retrieval.retrieve(q["question"], mode=mode, k=max(ks))
            latency[mode].append((time.perf_counter() - t0) * 1000)
            for k in ks:
                top = ranked[:k] if mode not in ("hypergraph", "hybrid", "hypergraph_noexp", "hypergraph_noent") \
                    else hybrid_retrieval.retrieve(q["question"], mode=mode, k=k)
                scores = retrieval_scores([p["text"] for p in top], q["evidence"], answers)
                rows.append({"mode": mode, "k": k, "id": q["id"], "type": q["type"], "lang": q["lang"],
                             "hops": q["hops"], **scores})
                if k == main_k:
                    per_question.append({
                        "mode": mode, "id": q["id"], "question": q["question"], **scores,
                        "retrieved": [{"chunk_id": p.get("chunk_id"), "score": p.get("score"),
                                       "expanded": p.get("expanded", False), "via": p.get("via", []),
                                       "text": p["text"][:160]} for p in top],
                    })
        print("  done:", {m: fmt(mean([r[m] for r in rows if r["mode"] == mode and r["k"] == main_k]))
                          for m in ("full_support", "answer_in_context")})

    # ── Optional: LLM answers ──────────────────────────────────────────────
    llm_rows = []
    if args.with_llm:
        for mode in ["no_rag"] + modes:
            print(f"\n✎ generating answers: {mode}")
            for i, q in enumerate(questions, 1):
                passages = [] if mode == "no_rag" else hybrid_retrieval.retrieve(q["question"], mode=mode, k=main_k)
                try:
                    if mode == "no_rag":
                        from backend import llm
                        reply = llm.get_chat_response(history=[], user_message=q["question"], language="ne")
                    else:
                        reply = generate_answer(q["question"], passages)
                    err = None
                except Exception as e:  # keep going; count as wrong
                    reply, err = "", str(e)
                answers = [q["answer"], *q["aliases"]]
                llm_rows.append({"mode": mode, "id": q["id"], "type": q["type"], "lang": q["lang"],
                                 "accuracy": 1.0 if contains_answer(reply, answers) else 0.0,
                                 "token_f1": max(token_f1(reply, a) for a in answers),
                                 "reply": reply, "error": err})
                print(f"  [{i}/{len(questions)}]", end="\r")

    # ── Aggregate ──────────────────────────────────────────────────────────
    def agg(filter_fn, mode, k):
        sel = [r for r in rows if r["mode"] == mode and r["k"] == k and filter_fn(r)]
        return {m: mean([r[m] for r in sel]) for m in RET_METRICS} | {"n": len(sel)}

    groups = {
        "all": lambda r: True,
        "single-hop (ne)": lambda r: r["type"] == "single" and r["lang"] == "ne",
        "multi-hop (ne)": lambda r: r["type"] == "multi" and r["lang"] == "ne",
        "English questions": lambda r: r["lang"] == "en",
    }
    summary = {"setup": setup, "retrieval": {}, "by_group": {}, "significance": {}, "latency_ms": {}, "llm": {}}
    for mode in modes:
        summary["retrieval"][mode] = {str(k): agg(groups["all"], mode, k) for k in ks}
        summary["by_group"][mode] = {g: agg(fn, mode, main_k) for g, fn in groups.items()}
        lat = sorted(latency[mode])
        summary["latency_ms"][mode] = {"mean": mean(lat), "p50": lat[len(lat) // 2], "p95": lat[int(len(lat) * 0.95) - 1]}

    def vec(mode, metric, fn=groups["all"]):
        sel = sorted((r for r in rows if r["mode"] == mode and r["k"] == main_k and fn(r)), key=lambda r: r["id"])
        return [r[metric] for r in sel]

    for mode in modes:
        if mode == "chunk":
            continue
        summary["significance"][mode] = {
            f"{metric} [{g}]": paired_bootstrap(vec(mode, metric, groups[g]), vec("chunk", metric, groups[g]))
            for metric in ("full_support", "answer_in_context", "evidence_recall")
            for g in ("all", "multi-hop (ne)")
        }

    if llm_rows:
        for mode in sorted({r["mode"] for r in llm_rows}, key=lambda m: (["no_rag"] + modes).index(m)):
            summary["llm"][mode] = {}
            for g, fn in groups.items():
                sel = [r for r in llm_rows if r["mode"] == mode and fn(r)]
                summary["llm"][mode][g] = {"accuracy": mean([r["accuracy"] for r in sel]),
                                           "token_f1": mean([r["token_f1"] for r in sel]),
                                           "errors": sum(1 for r in sel if r["error"]), "n": len(sel)}

    # ── Write outputs ──────────────────────────────────────────────────────
    name = args.name or f"{datetime.now():%Y%m%d_%H%M%S}_{settings.embedding_backend}"
    out_dir = os.path.join("evaluation", "results", name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "per_question.jsonl"), "w", encoding="utf-8") as f:
        for r in per_question:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        for r in llm_rows:
            f.write(json.dumps({"kind": "llm", **r}, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md = render_markdown(summary, modes, ks, main_k, per_question, questions)
    with open(os.path.join(out_dir, "results.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print("\n" + md)
    print(f"\nSaved to {out_dir}/")


def render_markdown(summary, modes, ks, main_k, per_question, questions) -> str:
    s = summary["setup"]
    L = []
    L.append("# HyperNepaliRAG vs conventional RAG — evaluation results\n")
    L.append(f"*Generated {s['date']} by `evaluation/run_comparison.py`.*\n")
    L.append("## Setup\n")
    L.append("| Item | Value |\n|---|---|")
    L.append(f"| Corpus | {s['documents']} documents, {s['chunks']} passages |")
    L.append(f"| Hypergraph | {s['hypergraph']['nodes']} entities, {s['hypergraph']['hyperedges']} hyperedges, "
             f"{s['hypergraph']['avg_entities_per_edge']} entities per hyperedge on average |")
    L.append(f"| Embeddings | {s['embedding_backend']}: {s['embedding_model']} |")
    L.append(f"| Entity extraction | {s['entity_extractor']} |")
    L.append(f"| Expansion | up to {s['expand_limit']} of k passages, {s['expand_hops']} hop(s) |")
    L.append(f"| Questions | {s['questions']} ({s['by_type']['single']} single-hop, {s['by_type']['multi']} multi-hop Nepali, "
             f"{s['english']} English) |")
    if s.get("chat_model"):
        L.append(f"| Chat model | {s['chat_model']} |")
    L.append("\nEvery mode returns the same number of passages k, so the comparison is fair.\n")

    L.append(f"## Table 1 — Retrieval quality, all questions\n")
    head = "| Mode | " + " | ".join(f"Recall@{k}" for k in ks) + " | " + \
           " | ".join(f"Full support@{k}" for k in ks) + f" | MRR@{main_k} | nDCG@{main_k} | Answer in context@{main_k} |"
    L.append(head)
    L.append("|" + "---|" * (1 + 2 * len(ks) + 3))
    for m in modes:
        r = summary["retrieval"][m]
        L.append(f"| {LABELS.get(m, m)} | " + " | ".join(fmt(r[str(k)]["evidence_recall"]) for k in ks) + " | "
                 + " | ".join(fmt(r[str(k)]["full_support"]) for k in ks)
                 + f" | {fmt(r[str(main_k)]['mrr'])} | {fmt(r[str(main_k)]['ndcg'])} | {fmt(r[str(main_k)]['answer_in_context'])} |")

    L.append(f"\n## Table 2 — By question type (k = {main_k})\n")
    groups = list(next(iter(summary["by_group"].values())).keys())
    L.append("| Mode | " + " | ".join(f"{g} — full support" for g in groups) + " | " +
             " | ".join(f"{g} — answer in context" for g in groups) + " |")
    L.append("|" + "---|" * (1 + 2 * len(groups)))
    for m in modes:
        g = summary["by_group"][m]
        L.append(f"| {LABELS.get(m, m)} | " + " | ".join(fmt(g[x]["full_support"]) for x in groups) + " | "
                 + " | ".join(fmt(g[x]["answer_in_context"]) for x in groups) + " |")
    L.append("\n(n = " + ", ".join(f"{x}: {summary['by_group'][modes[0]][x]['n']}" for x in groups) + ")")

    if summary["significance"]:
        L.append(f"\n## Table 3 — Difference from the chunk baseline (k = {main_k}, paired bootstrap, 2000 resamples)\n")
        L.append("| Mode | Metric [questions] | Δ vs chunk | 95% CI | p (Δ ≤ 0) |\n|---|---|---|---|---|")
        for m, d in summary["significance"].items():
            for metric, v in d.items():
                L.append(f"| {LABELS.get(m, m)} | {metric} | {v['diff']:+.3f} | [{v['ci_low']:+.3f}, {v['ci_high']:+.3f}] | {v['p_value']:.3f} |")

    L.append(f"\n## Table 4 — Retrieval latency (ms per question, k = {max(ks)})\n")
    L.append("| Mode | mean | p50 | p95 |\n|---|---|---|---|")
    for m in modes:
        v = summary["latency_ms"][m]
        L.append(f"| {LABELS.get(m, m)} | {v['mean']:.1f} | {v['p50']:.1f} | {v['p95']:.1f} |")

    if summary["llm"]:
        L.append(f"\n## Table 5 — Answer accuracy with the LLM (k = {main_k})\n")
        L.append("| Mode | " + " | ".join(f"{g} acc." for g in groups) + " | Token F1 (all) | Errors |")
        L.append("|" + "---|" * (len(groups) + 3))
        for m, d in summary["llm"].items():
            L.append(f"| {LABELS.get(m, m)} | " + " | ".join(fmt(d[g]["accuracy"]) for g in groups)
                     + f" | {fmt(d['all']['token_f1'])} | {d['all']['errors']} |")

    # Qualitative: multi-hop questions that the hypergraph solved and chunk RAG did not.
    by = defaultdict(dict)
    for r in per_question:
        by[r["id"]][r["mode"]] = r
    qmap = {q["id"]: q for q in questions}
    wins = [i for i, d in by.items() if qmap[i]["type"] == "multi" and "hypergraph" in d and "chunk" in d
            and d["hypergraph"]["full_support"] > d["chunk"]["full_support"]]
    losses = [i for i, d in by.items() if "hypergraph" in d and "chunk" in d
              and d["hypergraph"]["full_support"] < d["chunk"]["full_support"]]
    L.append(f"\n## Examples\n")
    L.append(f"Multi-hop questions where HyperNepaliRAG found all evidence and chunk RAG did not: "
             f"**{len(wins)}**. Questions where chunk RAG did better: **{len(losses)}**.\n")
    for i in wins[:5]:
        hg = by[i]["hypergraph"]
        bridges = sorted({v for p in hg["retrieved"] if p["expanded"] for v in p["via"]})
        L.append(f"- **{i}** {qmap[i]['question']} → *{qmap[i]['answer']}*"
                 + (f" (reached through: {', '.join(bridges)})" if bridges else ""))
    if losses:
        L.append("\nChunk RAG did better on: " + ", ".join(losses[:15]))
    L.append("\n## How to read this\n")
    L.append("- **Recall@k**: share of the gold evidence sentences that appear in the top k passages.")
    L.append("- **Full support@k**: the question gets 1 only if *every* evidence sentence was retrieved. "
             "For multi-hop questions this is the key metric: the LLM cannot answer without both facts.")
    L.append("- **Answer in context**: the gold answer string appears somewhere in the retrieved passages. "
             "It does not need an LLM, so it isolates retrieval quality.")
    L.append("- **Δ vs chunk** with a 95% CI that excludes 0 means the difference is unlikely to be chance "
             "on this question set.")
    if s["embedding_backend"] == "tfidf":
        L.append("- These numbers use the offline TF-IDF embeddings. Re-run with "
                 "`--backend ollama --model bge-m3 --with-llm` for the final thesis numbers.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
