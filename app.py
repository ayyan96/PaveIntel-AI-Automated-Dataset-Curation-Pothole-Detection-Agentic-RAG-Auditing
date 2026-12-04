"""Interactive, one-question, and two-scenario demo entry points."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from llm_auditor import LLMAuditor

ROOT = Path(__file__).resolve().parent
DEMO = [
    "How many boxes occupy less than 0.5% of image area? Cite examples.",
    "Does the training history suggest overfitting? Cite epochs.",
]


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--question")
    parser.add_argument(
        "--cached-only",
        action="store_true",
        help="Require an existing matching document index. Questions still use Gemini.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Directory containing data/annotations.json and data/training_metrics.json",
    )
    args = parser.parse_args()
    auditor = LLMAuditor(args.root, cached_only=args.cached_only)
    log = args.root / "outputs" / "audit_runs.jsonl"
    log.parent.mkdir(exist_ok=True)

    def ask(question):
        result = auditor.ask(question)
        for item in result["trace"]:
            if "tool" in item:
                print("[Tool]", item["tool"], item["arguments"])
        print(result["answer"])
        with log.open("a", encoding="utf8") as f:
            f.write(
                json.dumps(
                    dict(timestamp=datetime.now(timezone.utc).isoformat(), **result)
                )
                + "\n"
            )

    if args.demo:
        for query in DEMO:
            print(query)
            ask(query)
    elif args.question:
        ask(args.question)
    else:
        while True:
            try:
                query = input("Ask the pothole auditor (exit to quit)> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if query.lower() in ("exit", "quit"):
                break
            if query:
                ask(query)


if __name__ == "__main__":
    main()
