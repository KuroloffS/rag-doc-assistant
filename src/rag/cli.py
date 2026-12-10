"""Command line.

python -m rag.cli ingest                       # (re)build the index from DOCS_DIR
python -m rag.cli ask "How much is the overdraft fee?" --mode hybrid_rerank
"""

from __future__ import annotations

import argparse

from rag.config import Settings
from rag.index import DocumentIndex
from rag.pipeline import RAGPipeline
from rag.retrieve import MODES


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m rag.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ingest", help="build the index from the documents folder")
    ask = commands.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.add_argument("--mode", choices=MODES, default="hybrid_rerank")
    ask.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    settings = Settings.from_env()
    if args.command == "ingest":
        index = DocumentIndex.build(settings)
        sources = sorted({chunk.source for chunk in index.chunks})
        print(f"Indexed {len(index.chunks)} chunks from {len(sources)} files into {settings.index_dir}")
        return

    pipeline = RAGPipeline.from_settings(settings)
    answer = pipeline.answer(args.question, mode=args.mode, k=args.k)
    print(answer.text, "\n")
    for citation in answer.citations:
        where = citation.source + (f", page {citation.page}" if citation.page else "")
        print(f"[{citation.number}] {where}")
    print(
        f"\n{answer.llm} | {answer.mode} | {answer.timings_ms['total']:.0f} ms | tokens {answer.usage or '-'}"
    )


if __name__ == "__main__":
    main()
