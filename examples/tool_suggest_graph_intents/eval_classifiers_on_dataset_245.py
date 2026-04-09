"""
Evaluate intent classifiers on a generated labeled dataset (graph 245).

Metrics:
  - top1 accuracy
  - top3 accuracy
  - latency stats (avg, p50)

Steps:
  1) Load JSONL samples (each line: one user turn with gold_intent_id).
  2) Train tool-suggest AutoIntent on a train split of these samples.
  3) Evaluate tool-suggest and LLM baseline on test split.

Run:
  uv run python examples/tool_suggest_graph_intents/eval_classifiers_on_dataset_245.py --data data/tool_suggest_graph_intents/d245_samples.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
import time
from typing import Any

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart

from dialog2graph import Graph
from dialog2graph.intent_classification.intent_classifier import LLMIntentClassifier
from dialog2graph.intent_classification.tool_suggest_autointent import make_intent_id
from dialog2graph.simulation.two_agent import load_graph_dict_from_hf


def user_msg(text: str) -> ModelRequest:
    return ModelRequest(parts=[UserPromptPart(content=text)])


def assistant_msg(text: str) -> ModelResponse:
    return ModelResponse(parts=[TextPart(content=text)])


def _load_jsonl(path: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def _node_label(graph: Graph, node_id: int) -> str:
    node = graph.get_nodes_by_id(int(node_id)) or {}
    return str(node.get("label", node_id))


def _intent_id_for_edge(graph: Graph, source: int, target: int) -> str:
    src_label = _node_label(graph, source)
    tgt_label = _node_label(graph, target)
    return make_intent_id({"source": source, "target": target}, src_label, tgt_label)


def _llm_top3_predict(
    *,
    llm: ChatOpenAI,
    graph: Graph,
    topic: str,
    source_node_id: int,
    assistant_text: str,
    user_text: str,
) -> list[str]:
    """Ask LLM to return up to 3 ranked ids (one per line)."""
    src_label = _node_label(graph, source_node_id)
    edges = graph.get_edges_by_source(source_node_id)
    if not edges:
        return []

    options: list[str] = []
    for e in edges:
        tgt_label = _node_label(graph, int(e["target"]))
        iid = _intent_id_for_edge(graph, int(e["source"]), int(e["target"]))
        ex = e.get("utterances") or []
        ex_lines = "\n".join(f"    - {x}" for x in ex[:5]) if ex else "    - (none)"
        options.append(
            f"- id: {iid}\n"
            f"  target_state: {tgt_label}\n"
            f"  example_user_utterances:\n{ex_lines}"
        )

    prompt = (
        "You are an intent classifier inside a fixed dialog graph.\n"
        "Return the TOP 3 most likely intent ids from the candidates.\n"
        "Output format: one id per line, no extra text.\n\n"
        f"Topic: {topic}\n"
        f"Current state: {src_label}\n"
        f"Assistant last message: {assistant_text}\n"
        f"User message: {user_text}\n\n"
        "Candidates:\n"
        + "\n".join(options)
    )
    out = llm.invoke(prompt)
    text = str(getattr(out, "content", out)).strip()
    lines = [x.strip().strip("`").strip().strip('"').strip("'") for x in text.splitlines()]
    lines = [x for x in lines if x]
    # Keep unique, preserve order
    uniq: list[str] = []
    for x in lines:
        if x not in uniq:
            uniq.append(x)
    return uniq[:3]


async def main_async() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-file", type=str, default=".env")
    ap.add_argument("--dataset", type=str, default="voorhs/d2g_generated")
    ap.add_argument("--split", type=str, default="train")
    ap.add_argument("--hf-index", type=int, default=245)
    ap.add_argument("--data", type=str, default="data/tool_suggest_graph_intents/d245_samples.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-ratio", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--llm-model", type=str, default="gpt-4o-mini")
    ap.add_argument("--max-test", type=int, default=0, help="If >0, evaluate only first N test samples (faster).")

    ap.add_argument("--repo-path", type=str, default="data/tool_suggest_graph_intents/repo_d245_train.json")
    ap.add_argument("--collection", type=str, default="d245_intents_from_dialogs")
    ap.add_argument("--ai-preset", type=str, default="classic-light")
    ap.add_argument("--formatter-max-len", type=int, default=8000)
    ap.add_argument("--min-train-samples", type=int, default=200, help="Fail fast if training split is too small.")
    args = ap.parse_args()

    load_dotenv(args.env_file, override=False)
    if not (os.environ.get("OPENAI_API_KEY") or "").strip():
        raise RuntimeError("OPENAI_API_KEY is not set")

    graph_dict, topic = load_graph_dict_from_hf(args.dataset, args.split, args.hf_index)
    graph = Graph(graph_dict)

    rows = _load_jsonl(args.data)
    if not rows:
        raise RuntimeError(f"No samples in {args.data}")

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    n_train = int(len(rows) * args.train_ratio)
    train_rows = rows[:n_train]
    test_rows = rows[n_train:]
    if not test_rows:
        raise RuntimeError("Test split is empty; decrease --train-ratio")
    if len(train_rows) < args.min_train_samples:
        raise RuntimeError(
            f"Train split too small for autointent stratification: {len(train_rows)} < {args.min_train_samples}. "
            "Generate more samples (increase --n-dialogs/--max-rounds/--min-per-intent)."
        )

    # --- Train tool-suggest on train_rows
    from tool_suggest import LocalBackendConfig, ToolSuggestClient, ToolSuggestConfig
    from tool_suggest.models import Sample
    from tool_suggest.services.formatter import SampleFormatter
    from tool_suggest.services.repository.json_file import JSONFileRepository
    from tool_suggest.services.suggester import AutoIntentSuggester
    from autointent import OptimizationConfig
    from autointent.configs import OpenaiEmbeddingConfig

    if os.path.exists(args.repo_path):
        os.remove(args.repo_path)
    os.makedirs(os.path.dirname(args.repo_path), exist_ok=True)

    repository = JSONFileRepository(args.repo_path, collection_name=args.collection)
    cfg = OptimizationConfig.from_preset(args.ai_preset)
    cfg.embedder_config = OpenaiEmbeddingConfig()
    suggester = AutoIntentSuggester(
        formatter=SampleFormatter(max_len=args.formatter_max_len),
        config=cfg,
        multilabel=False,
    )
    client = ToolSuggestClient(
        ToolSuggestConfig(
            collection_name=args.collection,
            local_backend=LocalBackendConfig(repository=repository, suggester=suggester, selector=None),
        )
    )

    samples: list[Sample] = []
    for r in train_rows:
        src_label = str(r.get("source_label") or _node_label(graph, int(r["source_node_id"])))
        ctx = [
            assistant_msg(f"[graph_state] {src_label}"),
            assistant_msg(f"[topic] {topic}"),
            assistant_msg(str(r["assistant_text"])),
            user_msg(str(r["user_text"])),
        ]
        samples.append(
            Sample(
                context=ctx,
                tools=[str(r["gold_intent_id"])],
                data={"dialogue_id": r.get("dialogue_id"), "turn_idx": r.get("turn_idx")},
                parent_context=None,
            )
        )

    await client.record_bulk(samples, wait=True)
    await client.train()

    # --- Evaluate
    llm = ChatOpenAI(model=args.llm_model, temperature=0)

    auto_top1 = 0
    auto_top3 = 0
    llm_top1 = 0
    llm_top3 = 0
    auto_lat: list[float] = []
    llm_lat: list[float] = []

    test_iter = test_rows[: args.max_test] if args.max_test and args.max_test > 0 else test_rows
    for r in test_iter:
        gold = str(r["gold_intent_id"])
        src_node = int(r["source_node_id"])
        src_label = str(r.get("source_label") or _node_label(graph, src_node))
        assistant_text = str(r["assistant_text"])
        user_text = str(r["user_text"])

        ctx = [
            assistant_msg(f"[graph_state] {src_label}"),
            assistant_msg(f"[topic] {topic}"),
            assistant_msg(assistant_text),
            user_msg(user_text),
        ]

        t0 = time.perf_counter()
        sugg = await client.suggest(context=ctx, top_k=args.top_k)
        auto_lat.append(time.perf_counter() - t0)
        pred_ids = [s.id for s in sugg]
        if pred_ids and pred_ids[0] == gold:
            auto_top1 += 1
        if gold in pred_ids[:3]:
            auto_top3 += 1

        # LLM baseline: request TOP3 once, derive TOP1 from its first item.
        t1 = time.perf_counter()
        try:
            llm_top3_list = _llm_top3_predict(
                llm=llm,
                graph=graph,
                topic=topic,
                source_node_id=src_node,
                assistant_text=assistant_text,
                user_text=user_text,
            )
        except Exception:
            llm_top3_list = []
        llm_lat.append(time.perf_counter() - t1)
        if llm_top3_list and llm_top3_list[0] == gold:
            llm_top1 += 1
        if gold in llm_top3_list:
            llm_top3 += 1

    n = len(test_iter)
    report = {
        "graph_index": args.hf_index,
        "topic": topic,
        "n_total": len(rows),
        "n_train": len(train_rows),
        "n_test": n,
        "metrics": {
            "autointent_top1": auto_top1 / n,
            "autointent_top3": auto_top3 / n,
            "llm_top1": llm_top1 / n,
            "llm_top3": llm_top3 / n,
        },
        "latency_s": {
            "autointent_avg": sum(auto_lat) / len(auto_lat),
            "autointent_p50": statistics.median(auto_lat),
            "llm_avg": sum(llm_lat) / len(llm_lat),
            "llm_p50": statistics.median(llm_lat),
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()

