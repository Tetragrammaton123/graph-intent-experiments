"""
Evaluate intent classification on a fixed dialog graph:

- Train tool-suggest AutoIntent on graph edges (intent = edge).
- Generate evaluation trajectories by sampling edges from the graph.
- Compare AutoIntent predictions against an LLM baseline classifier that chooses
  among outgoing edges in the current state (no tool-suggest).

Default graph: voorhs/d2g_generated, row index 245.

Run:
  uv run python examples/tool_suggest_graph_intents/eval_autointent_vs_llm.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
import time
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart

from dialog2graph import Graph
from dialog2graph.intent_classification.tool_suggest_autointent import (
    build_samples_from_graph,
    make_intent_id,
    split_samples,
)
from dialog2graph.intent_classification.intent_classifier import LLMIntentClassifier, ToolSuggestIntentClassifier
from dialog2graph.simulation.two_agent import load_graph_dict_from_hf


def user_msg(text: str) -> ModelRequest:
    return ModelRequest(parts=[UserPromptPart(content=text)])


def assistant_msg(text: str) -> ModelResponse:
    return ModelResponse(parts=[TextPart(content=text)])


@dataclass(frozen=True)
class EvalExample:
    source_node_id: int
    user_text: str
    assistant_text: str
    gold_intent_id: str


def _invoke_text(llm: ChatOpenAI, prompt: str) -> str:
    out = llm.invoke(prompt)
    return str(getattr(out, "content", out)).strip()


def llm_baseline_predict_intent_id(
    *,
    llm: ChatOpenAI,
    graph: Graph,
    topic: str,
    source_node_id: int,
    assistant_text: str,
    user_text: str,
) -> str:
    """Pick best outgoing edge id from the current node using LLM."""
    src = graph.get_nodes_by_id(source_node_id) or {}
    src_label = str(src.get("label", source_node_id))

    edges = graph.get_edges_by_source(source_node_id)
    if not edges:
        return ""

    options: list[str] = []
    for e in edges:
        tgt = graph.get_nodes_by_id(int(e["target"])) or {}
        tgt_label = str(tgt.get("label", int(e["target"])))
        iid = make_intent_id(e, src_label, tgt_label)
        ex = e.get("utterances") or []
        ex_lines = "\n".join(f"    - {x}" for x in ex[:5])
        options.append(
            f"- id: {iid}\n"
            f"  target_state: {tgt_label}\n"
            f"  example_user_utterances:\n{ex_lines if ex_lines else '    - (none)'}"
        )

    prompt = (
        "You are an intent classifier inside a fixed dialog graph.\n"
        "You MUST choose exactly one intent id from the candidates.\n\n"
        f"Topic: {topic}\n"
        f"Current state: {src_label}\n"
        f"Assistant last message: {assistant_text}\n"
        f"User message: {user_text}\n\n"
        "Candidates:\n"
        + "\n".join(options)
        + "\n\n"
        "Return ONLY the chosen id, exactly as written (no quotes, no extra text)."
    )

    pred = _invoke_text(llm, prompt)
    # Be tolerant to accidental formatting.
    pred = pred.strip().strip("`").strip().strip('"').strip("'")
    return pred


def user_llm_generate_message(
    *,
    llm: ChatOpenAI,
    topic: str,
    state_label: str,
    assistant_text: str,
    edge_utterances: list[str],
) -> str:
    """Generate a user utterance consistent with a chosen edge (intent)."""
    ex_lines = "\n".join(f"- {x}" for x in edge_utterances[:8]) if edge_utterances else "- (none)"
    prompt = (
        "You are the user in a fixed dialog graph simulation.\n"
        "Write ONE realistic user message.\n"
        "It must match the given intent examples (paraphrase; do not copy verbatim if possible).\n\n"
        f"Topic: {topic}\n"
        f"Current state: {state_label}\n"
        f"Assistant last message: {assistant_text}\n"
        "Intent examples (user utterances that should trigger the transition):\n"
        f"{ex_lines}\n\n"
        "Output ONLY the user message."
    )
    msg = _invoke_text(llm, prompt)
    msg = msg.strip().strip("`").strip().strip('"').strip("'")
    return msg


def generate_eval_examples(
    *,
    graph: Graph,
    topic: str,
    n_dialogs: int,
    max_rounds: int,
    seed: int,
    user_llm: ChatOpenAI | None = None,
) -> list[EvalExample]:
    """Generate (state, user_text)->intent examples by sampling edges."""
    rng = random.Random(seed)
    start = next(n["id"] for n in graph.graph_dict["nodes"] if n.get("is_start"))
    out: list[EvalExample] = []

    for _ in range(n_dialogs):
        current = int(start)

        # opening assistant text for current node (use node utterance)
        node = graph.get_nodes_by_id(current) or {}
        node_utts = node.get("utterances") or []
        assistant_text = node_utts[0] if node_utts else f"[{node.get('label', current)}]"

        for _r in range(max_rounds):
            edges = graph.get_edges_by_source(current)
            if not edges:
                break
            e = rng.choice(edges)

            src = graph.get_nodes_by_id(int(e["source"])) or {}
            tgt = graph.get_nodes_by_id(int(e["target"])) or {}
            src_label = str(src.get("label", int(e["source"])))
            tgt_label = str(tgt.get("label", int(e["target"])))

            iid = make_intent_id(e, src_label, tgt_label)
            u_utts = list(e.get("utterances") or [])
            if user_llm is None:
                user_text = u_utts[0] if u_utts else ""
            else:
                user_text = user_llm_generate_message(
                    llm=user_llm,
                    topic=topic,
                    state_label=src_label,
                    assistant_text=assistant_text,
                    edge_utterances=u_utts,
                )
            if not user_text:
                break

            out.append(
                EvalExample(
                    source_node_id=int(e["source"]),
                    user_text=str(user_text),
                    assistant_text=str(assistant_text),
                    gold_intent_id=iid,
                )
            )

            current = int(e["target"])
            node = graph.get_nodes_by_id(current) or {}
            node_utts = node.get("utterances") or []
            assistant_text = node_utts[0] if node_utts else f"[{node.get('label', current)}]"

    return out


async def main_async() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="voorhs/d2g_generated")
    ap.add_argument("--split", type=str, default="train")
    ap.add_argument("--hf-index", type=int, default=245)
    ap.add_argument("--env-file", type=str, default=".env")

    ap.add_argument("--repo-path", type=str, default="data/tool_suggest_graph_intents/repo_eval.json")
    ap.add_argument("--collection", type=str, default="d2g_graph_intents_eval")
    ap.add_argument("--ai-preset", type=str, default="classic-light")
    ap.add_argument("--formatter-max-len", type=int, default=8000)
    ap.add_argument("--dev-ratio", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--n-dialogs", type=int, default=40)
    ap.add_argument("--max-rounds", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--llm-model", type=str, default="gpt-4o-mini")
    ap.add_argument(
        "--eval-user-llm",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="If enabled, generate user messages via LLM (paraphrases) instead of using edge utterances verbatim.",
    )
    args = ap.parse_args()

    load_dotenv(args.env_file, override=False)
    if not (os.environ.get("OPENAI_API_KEY") or "").strip():
        raise RuntimeError("OPENAI_API_KEY is not set")

    graph_dict, topic = load_graph_dict_from_hf(args.dataset, args.split, args.hf_index)
    graph = Graph(graph_dict)

    # --- train AutoIntent via tool-suggest
    ts_mod = __import__("tool_suggest", fromlist=["ToolSuggestClient"])
    ToolSuggestClient = getattr(ts_mod, "ToolSuggestClient")
    ToolSuggestConfig = getattr(ts_mod, "ToolSuggestConfig")
    LocalBackendConfig = getattr(ts_mod, "LocalBackendConfig")
    from tool_suggest.services.repository.json_file import JSONFileRepository
    from tool_suggest.services.formatter import SampleFormatter
    from tool_suggest.services.suggester import AutoIntentSuggester
    from autointent import OptimizationConfig
    from autointent.configs import OpenaiEmbeddingConfig

    repo_file = args.repo_path
    os.makedirs(os.path.dirname(repo_file), exist_ok=True)
    if os.path.exists(repo_file):
        os.remove(repo_file)

    repository = JSONFileRepository(repo_file, collection_name=args.collection)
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

    min_per_intent = getattr(cfg.data_config, "examples_per_intent", None)
    all_samples = build_samples_from_graph(
        graph_dict,
        topic=topic,
        seed=args.seed,
        min_examples_per_intent=min_per_intent,
    )
    split = split_samples(all_samples, seed=args.seed, dev_ratio=args.dev_ratio)
    await client.record_bulk(split.train, wait=True)
    await client.train()

    # --- build evaluation set (graph-generated)
    llm = ChatOpenAI(model=args.llm_model, temperature=0)
    llm_classifier = LLMIntentClassifier(llm)
    user_llm = llm if args.eval_user_llm else None
    eval_set = generate_eval_examples(
        graph=graph,
        topic=topic,
        n_dialogs=args.n_dialogs,
        max_rounds=args.max_rounds,
        seed=args.seed + 1,
        user_llm=user_llm,
    )

    auto_top1 = 0
    auto_topk = 0
    llm_top1 = 0
    n = 0
    auto_lat: list[float] = []
    llm_lat: list[float] = []

    for ex in eval_set:
        n += 1
        src = graph.get_nodes_by_id(ex.source_node_id) or {}
        src_label = str(src.get("label", ex.source_node_id))

        # Build tool-suggest context in the same shape used for training.
        ctx = [
            assistant_msg(f"[graph_state] {src_label}"),
            assistant_msg(f"[topic] {topic}"),
            assistant_msg(ex.assistant_text),
            user_msg(ex.user_text),
        ]

        t0 = time.perf_counter()
        sugg = await client.suggest(context=ctx, top_k=args.top_k)
        auto_lat.append(time.perf_counter() - t0)
        pred_ids = [s.id for s in sugg]
        if pred_ids and pred_ids[0] == ex.gold_intent_id:
            auto_top1 += 1
        if any(p == ex.gold_intent_id for p in pred_ids):
            auto_topk += 1

        pred = llm_classifier.predict(
            graph=graph,
            graph=graph,
            topic=topic,
            source_node_id=ex.source_node_id,
            assistant_text=ex.assistant_text,
            user_text=ex.user_text,
        )
        llm_lat.append(pred.latency_s)
        if pred.intent_id == ex.gold_intent_id:
            llm_top1 += 1

    # tool-suggest wrapper for convenience (optional external use)
    _ = ToolSuggestIntentClassifier(client, topic=topic)

    report = {
        "graph_index": args.hf_index,
        "topic": topic,
        "n_eval": n,
        "eval_user_llm": bool(args.eval_user_llm),
        "autointent_top1": (auto_top1 / n if n else 0.0),
        f"autointent_top{args.top_k}": (auto_topk / n if n else 0.0),
        "llm_top1": (llm_top1 / n if n else 0.0),
        "latency_s": {
            "autointent_avg": (sum(auto_lat) / len(auto_lat) if auto_lat else None),
            "autointent_p50": (statistics.median(auto_lat) if auto_lat else None),
            "llm_avg": (sum(llm_lat) / len(llm_lat) if llm_lat else None),
            "llm_p50": (statistics.median(llm_lat) if llm_lat else None),
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()

