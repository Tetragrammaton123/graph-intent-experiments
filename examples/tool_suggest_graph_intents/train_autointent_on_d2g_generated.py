"""
Train tool-suggest AutoIntent on a single fixed dialog graph (d2g_generated).

Prereqs:
  - `.env` contains OPENAI_API_KEY (and optionally OPENAI_BASE_URL for a proxy)
  - tool-suggest installed (requires SSH access):
      uv sync --extra toolsuggest

Run:
  uv run python examples/tool_suggest_graph_intents/train_autointent_on_d2g_generated.py --hf-index 0
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from dialog2graph.simulation.two_agent import load_graph_dict_from_hf
from dialog2graph.intent_classification.tool_suggest_autointent import (
    dump_label_map_from_graph,
    train_autointent_on_graph,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="voorhs/d2g_generated")
    ap.add_argument("--hf-index", type=int, default=0)
    ap.add_argument("--split", type=str, default="train")
    ap.add_argument("--repo-path", type=str, default="data/tool_suggest_graph_intents/repo.json")
    ap.add_argument("--collection", type=str, default="d2g_graph_intents")
    ap.add_argument("--ai-preset", type=str, default="classic-light")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dev-ratio", type=float, default=0.25)
    ap.add_argument("--chunk-size", type=int, default=200)
    ap.add_argument("--env-file", type=str, default=".env")
    ap.add_argument("--dump-label-map", type=str, default="data/tool_suggest_graph_intents/label_map.json")
    ap.add_argument(
        "--reset-repo",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Delete repo_path before training (recommended; avoids mixed/invalid JSONL from old runs).",
    )
    ap.add_argument("--formatter-max-len", type=int, default=8000, help="SampleFormatter max_len (character/4 budget).")
    args = ap.parse_args()

    graph_dict, topic = load_graph_dict_from_hf(args.dataset, args.split, args.hf_index)

    Path(args.repo_path).parent.mkdir(parents=True, exist_ok=True)
    if args.dump_label_map:
        dump_label_map_from_graph(graph_dict, args.dump_label_map)

    metrics = asyncio.run(
        train_autointent_on_graph(
            graph_dict=graph_dict,
            topic=topic,
            repo_path=args.repo_path,
            collection_name=args.collection,
            ai_preset=args.ai_preset,
            multilabel=False,
            seed=args.seed,
            dev_ratio=args.dev_ratio,
            chunk_size=args.chunk_size,
            env_file=args.env_file,
            reset_repo=args.reset_repo,
            formatter_max_len=args.formatter_max_len,
        )
    )

    print("topic:", topic)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

