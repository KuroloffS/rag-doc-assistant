"""Evaluate the assistant.

Retrieval (no LLM needed): for each question, is the passage holding the evidence phrase
in the top-k? Reported as hit@k and MRR for every retrieval mode.

Generation (needs an LLM, --generation): an LLM judge scores each answer for
faithfulness (supported by the passages) and correctness (matches the reference).
Unanswerable questions must be refused. Latency, tokens and cost are reported too.

Usage:
    python eval/run_eval.py
    python eval/run_eval.py --generation
    python eval/run_eval.py --modes hybrid_rerank --min-hit-rate 0.75     # CI gate
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag.config import Settings  # noqa: E402
from rag.generate import format_context, make_llm, message_text  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from rag.retrieve import MODES  # noqa: E402

JUDGE_PROMPT = """You are grading a question-answering system.

Question: {question}
Reference answer: {reference}

Context passages the system was given:
{context}

System answer: {answer}

Return only JSON: {{"faithful": 0 or 1, "correct": 0 or 1, "reason": "one short sentence"}}
- faithful = 1 if every claim in the system answer is supported by the context passages.
- correct = 1 if the system answer agrees with the reference answer (wording may differ)."""


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def first_hit_rank(texts: list[str], evidence: str) -> int | None:
    target = normalize(evidence)
    for rank, text in enumerate(texts, start=1):
        if target in normalize(text):
            return rank
    return None


def load_questions(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def retrieval_eval(pipeline: RAGPipeline, questions: list[dict], modes: list[str], k: int) -> dict:
    answerable = [q for q in questions if q.get("evidence")]
    results = {}
    for mode in modes:
        ranks, timings, misses = [], [], []
        for q in answerable:
            started = time.perf_counter()
            retrieved = pipeline.retriever.retrieve(q["question"], mode=mode, k=k)
            timings.append((time.perf_counter() - started) * 1000)
            rank = first_hit_rank([r.chunk.text for r in retrieved], q["evidence"])
            ranks.append(rank)
            if rank is None:
                misses.append(q["id"])
        results[mode] = {
            "hit_rate": round(sum(r is not None for r in ranks) / len(ranks), 3),
            "mrr": round(sum(1 / r for r in ranks if r) / len(ranks), 3),
            "p50_ms": round(statistics.median(timings), 1),
            "questions": len(ranks),
            "misses": misses,
        }
    return results


def parse_judgement(text: str) -> dict:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    return {
        "faithful": int(data.get("faithful", 0)),
        "correct": int(data.get("correct", 0)),
        "reason": str(data.get("reason", "unparseable judge output")),
    }


def generation_eval(pipeline: RAGPipeline, questions: list[dict], mode: str, k: int, judge_llm) -> dict:
    rows, latencies, tokens, costs = [], [], [], []
    for q in questions:
        answer = pipeline.answer(q["question"], mode=mode, k=k)
        latencies.append(answer.timings_ms["total"])
        tokens.append(answer.usage.get("total_tokens", 0))
        costs.append(answer.cost_usd)
        row = {
            "id": q["id"],
            "answer": answer.text,
            "refused": answer.refused,
            "cited": bool(answer.citations),
        }
        if q.get("reference_answer") is None:  # unanswerable: the right behaviour is to refuse
            row["correct_refusal"] = answer.refused
        else:
            verdict = judge_llm.invoke(
                JUDGE_PROMPT.format(
                    question=q["question"],
                    reference=q["reference_answer"],
                    context=format_context(answer.contexts),
                    answer=answer.text,
                )
            )
            row |= parse_judgement(message_text(verdict))
        rows.append(row)

    graded = [r for r in rows if "faithful" in r]
    unanswerable = [r for r in rows if "correct_refusal" in r]

    def share(values: list[bool]) -> float | None:
        return round(sum(values) / len(values), 3) if values else None

    return {
        "mode": mode,
        "llm": pipeline.llm_name,
        "faithfulness": share([r["faithful"] == 1 for r in graded]),
        "correctness": share([r["correct"] == 1 for r in graded]),
        "citation_rate": share([r["cited"] for r in graded]),
        "refusal_accuracy": share([r["correct_refusal"] for r in unanswerable]),
        "p50_latency_ms": round(statistics.median(latencies), 1),
        "p95_latency_ms": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 1),
        "avg_tokens": round(statistics.mean(tokens), 1),
        "avg_cost_usd": round(statistics.mean(costs), 6),
        "rows": rows,
    }


def to_markdown(retrieval: dict, generation: dict | None, k: int) -> str:
    lines = [
        f"## Retrieval (k = {k})",
        "",
        f"| Mode | Hit@{k} | MRR | p50 latency (ms) |",
        "| --- | --- | --- | --- |",
    ]
    for mode, r in retrieval.items():
        lines.append(f"| {mode} | {r['hit_rate']:.0%} | {r['mrr']:.3f} | {r['p50_ms']} |")
    if generation:
        g = generation
        lines += ["", f"## Answers ({g['mode']}, {g['llm']})", "", "| Metric | Value |", "| --- | --- |"]
        for key in ("faithfulness", "correctness", "citation_rate", "refusal_accuracy"):
            value = g[key]
            lines.append(f"| {key.replace('_', ' ')} | {'n/a' if value is None else f'{value:.0%}'} |")
        lines += [
            f"| p50 / p95 latency | {g['p50_latency_ms']} / {g['p95_latency_ms']} ms |",
            f"| avg tokens per answer | {g['avg_tokens']} |",
            f"| avg cost per answer | ${g['avg_cost_usd']:.5f} |",
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--questions", default=str(ROOT / "eval" / "questions.jsonl"))
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--generation", action="store_true", help="also grade answers with an LLM judge")
    parser.add_argument(
        "--min-hit-rate", type=float, default=None, help="fail if the last mode is below this"
    )
    parser.add_argument("--out-dir", default=str(ROOT / "eval" / "results"))
    args = parser.parse_args()

    settings = Settings.from_env()
    questions = load_questions(args.questions)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    pipeline = RAGPipeline.from_settings(settings)

    retrieval = retrieval_eval(pipeline, questions, modes, args.k)
    generation = None
    if args.generation:
        judge = make_llm(settings)
        if judge is None or pipeline.llm is None:
            sys.exit("--generation needs an LLM: set LLM_BASE_URL / LLM_API_KEY / LLM_MODEL")
        generation = generation_eval(pipeline, questions, modes[-1], args.k, judge)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = to_markdown(retrieval, generation, args.k)
    (out_dir / "results.md").write_text(report)
    (out_dir / "results.json").write_text(
        json.dumps({"retrieval": retrieval, "generation": generation}, indent=2)
    )
    print(report)

    if args.min_hit_rate is not None and retrieval[modes[-1]]["hit_rate"] < args.min_hit_rate:
        sys.exit(f"Hit rate {retrieval[modes[-1]]['hit_rate']:.0%} is below {args.min_hit_rate:.0%}")


if __name__ == "__main__":
    main()
