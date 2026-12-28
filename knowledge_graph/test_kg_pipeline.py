"""Command-line smoke test for the Hybrid-RAG KnowledgeGraphRAG pipeline."""

import argparse
import json
import os

from dotenv import load_dotenv

from .kg_pipeline import ask_knowledge_graph
from .neo4j_connection import PROJECT_DIR


def main() -> int:
    load_dotenv(PROJECT_DIR / ".env")

    parser = argparse.ArgumentParser(
        description="Ask a question against the Hybrid-RAG Neo4j knowledge graph."
    )
    parser.add_argument(
        "--question",
        default="What benefits are available under the Seed Village Scheme?",
        help="Natural-language question to ask.",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--model", default="gpt-4o-mini")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        parser.error("OPENAI_API_KEY is missing from the project .env file.")

    try:
        result = ask_knowledge_graph(
            question=args.question,
            top_k=args.top_k,
            model=args.model,
        )
        print("=" * 72)
        print("HYBRID-RAG KNOWLEDGE GRAPH ANSWER")
        print("=" * 72)
        print(f"Question: {result['question']}")
        print(f"Model   : {result['model']}")
        print("-" * 72)
        print(result["answer"])
        print("-" * 72)
        print("Sources:")
        for source in result["sources"]:
            print(
                f"{source['citation']} {source['name']} "
                f"({source['source']}, line(s): {source['source_lines']})"
            )
        print("-" * 72)
        print(f"Graph records retrieved: {result['retrieval']['result_count']}")
        print("=" * 72)
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
