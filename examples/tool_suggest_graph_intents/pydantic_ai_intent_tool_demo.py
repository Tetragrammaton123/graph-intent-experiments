"""
PydanticAI integration demo: intent classification tool with RunContext.

Why:
  - Provides a single "intent classifier" tool you can switch between:
      - tool-suggest (AutoIntent)
      - LLM baseline
  - Tool receives `ctx: RunContext`, so it can access deps (graph, state, etc.)
    and conversation history.

Run (graph index 245):
  uv run python examples/tool_suggest_graph_intents/pydantic_ai_intent_tool_demo.py --hf-index 245 --mode toolsuggest
  uv run python examples/tool_suggest_graph_intents/pydantic_ai_intent_tool_demo.py --hf-index 245 --mode llm
"""

from __future__ import annotations

import argparse
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Literal

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIModel

from dialog2graph import Graph
from dialog2graph.intent_classification.intent_classifier import (
    LLMIntentClassifier,
    ToolSuggestIntentClassifier,
)
from dialog2graph.intent_classification.tool_suggest_autointent import (
    build_samples_from_graph,
    make_intent_id,
    split_samples,
)
from dialog2graph.simulation.two_agent import load_graph_dict_from_hf


class IntentToolResult(BaseModel):
    intent_id: str
    latency_s: float = Field(ge=0)
    backend: str


class SystemStep(BaseModel):
    chosen_intent_id: str
    target_node_id: int
    assistant_text: str
    classifier_latency_s: float
    classifier_backend: str


@dataclass
class Deps:
    graph: Graph
    topic: str
    current_node_id: int
    mode: Literal["toolsuggest", "llm"]
    llm_classifier: LLMIntentClassifier
    toolsuggest_classifier: ToolSuggestIntentClassifier | None


def _node_label(graph: Graph, node_id: int) -> str:
    node = graph.get_nodes_by_id(node_id) or {}
    return str(node.get("label", node_id))


def _node_utterance(graph: Graph, node_id: int, *, seed: int) -> str:
    node = graph.get_nodes_by_id(node_id) or {}
    utts = node.get("utterances") or []
    if not utts:
        return f"[{_node_label(graph, node_id)}]"
    return random.Random(seed + node_id).choice(list(utts))


def _candidate_block(graph: Graph, source_node_id: int) -> str:
    src_label = _node_label(graph, source_node_id)
    edges = graph.get_edges_by_source(source_node_id)
    lines: list[str] = []
    for e in edges:
        tgt_id = int(e["target"])
        tgt_label = _node_label(graph, tgt_id)
        iid = make_intent_id(e, src_label, tgt_label)
        ex = e.get("utterances") or []
        ex_lines = "\n".join(f"    - {x}" for x in ex[:5]) if ex else "    - (none)"
        lines.append(
            f"- id: {iid}\n"
            f"  target_node_id: {tgt_id}\n"
            f"  target_state: {tgt_label}\n"
            f"  example_user_utterances:\n{ex_lines}"
        )
    return "\n".join(lines) if lines else "(no outgoing edges)"


def build_trained_toolsuggest_client(
    *,
    graph_dict: dict[str, Any],
    topic: str,
    repo_path: str,
    collection: str,
    ai_preset: str,
    formatter_max_len: int,
    seed: int,
) -> Any:
    """
    Train a local ToolSuggestClient with AutoIntent.

    Returns:
      ToolSuggestClient (trained).
    """
    from tool_suggest import LocalBackendConfig, ToolSuggestClient, ToolSuggestConfig
    from tool_suggest.services.formatter import SampleFormatter
    from tool_suggest.services.repository.json_file import JSONFileRepository
    from tool_suggest.services.suggester import AutoIntentSuggester
    from autointent import OptimizationConfig
    from autointent.configs import OpenaiEmbeddingConfig

    if os.path.exists(repo_path):
        os.remove(repo_path)
    os.makedirs(os.path.dirname(repo_path), exist_ok=True)

    repository = JSONFileRepository(repo_path, collection_name=collection)
    cfg = OptimizationConfig.from_preset(ai_preset)
    cfg.embedder_config = OpenaiEmbeddingConfig()

    suggester = AutoIntentSuggester(
        formatter=SampleFormatter(max_len=formatter_max_len),
        config=cfg,
        multilabel=False,
    )

    client = ToolSuggestClient(
        ToolSuggestConfig(
            collection_name=collection,
            local_backend=LocalBackendConfig(repository=repository, suggester=suggester, selector=None),
        )
    )

    # oversample to satisfy cfg.data_config.examples_per_intent
    min_per_intent = getattr(cfg.data_config, "examples_per_intent", None)
    samples = build_samples_from_graph(
        graph_dict,
        topic=topic,
        seed=seed,
        min_examples_per_intent=min_per_intent,
    )
    split = split_samples(samples, seed=seed, dev_ratio=0.2)

    import asyncio

    async def _train():
        await client.record_bulk(split.train, wait=True)
        await client.train()

    asyncio.run(_train())
    return client


def build_agent(model_name: str) -> Agent[Deps, SystemStep]:
    model = OpenAIModel(model_name)
    agent: Agent[Deps, SystemStep] = Agent(
        model=model,
        output_type=SystemStep,
        deps_type=Deps,
    )

    @agent.instructions
    def _instructions(ctx: RunContext[Deps]) -> str:
        g = ctx.deps.graph
        node_id = ctx.deps.current_node_id
        label = _node_label(g, node_id)
        return (
            "You are the SYSTEM agent in a fixed dialog graph.\n"
            "Your job is to:\n"
            "1) Call the `classify_intent` tool to classify the user's intent among outgoing edges.\n"
            "2) Return a SystemStep JSON with chosen_intent_id, target_node_id, assistant_text.\n\n"
            f"Topic: {ctx.deps.topic}\n"
            f"Current node_id: {node_id}\n"
            f"Current state label: {label}\n"
            "Candidates (must choose one of these ids):\n"
            f"{_candidate_block(g, node_id)}\n"
        )

    @agent.tool
    def classify_intent(
        ctx: RunContext[Deps],
        *,
        assistant_text: str,
        user_text: str,
        source_node_id: int,
        top_k: int = 5,
    ) -> IntentToolResult:
        t0 = time.perf_counter()
        if ctx.deps.mode == "toolsuggest":
            if ctx.deps.toolsuggest_classifier is None:
                raise RuntimeError("toolsuggest_classifier is not initialized")
            pred = ctx.deps.toolsuggest_classifier.predict(
                graph=ctx.deps.graph,
                topic=ctx.deps.topic,
                source_node_id=source_node_id,
                assistant_text=assistant_text,
                user_text=user_text,
                top_k=top_k,
            )
            return IntentToolResult(
                intent_id=pred.intent_id,
                latency_s=pred.latency_s,
                backend="toolsuggest",
            )
        else:
            pred = ctx.deps.llm_classifier.predict(
                graph=ctx.deps.graph,
                topic=ctx.deps.topic,
                source_node_id=source_node_id,
                assistant_text=assistant_text,
                user_text=user_text,
                top_k=top_k,
            )
            return IntentToolResult(
                intent_id=pred.intent_id,
                latency_s=pred.latency_s,
                backend="llm",
            )

    return agent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-file", type=str, default=".env")
    ap.add_argument("--dataset", type=str, default="voorhs/d2g_generated")
    ap.add_argument("--split", type=str, default="train")
    ap.add_argument("--hf-index", type=int, default=245)
    ap.add_argument("--mode", choices=("toolsuggest", "llm"), default="toolsuggest")
    ap.add_argument("--model", type=str, default="gpt-4o-mini")
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--ai-preset", type=str, default="classic-light")
    ap.add_argument("--formatter-max-len", type=int, default=8000)
    ap.add_argument("--repo-path", type=str, default="data/tool_suggest_graph_intents/repo_pydai.json")
    ap.add_argument("--collection", type=str, default="d2g_graph_intents_pydai")
    args = ap.parse_args()

    load_dotenv(args.env_file, override=False)
    if not (os.environ.get("OPENAI_API_KEY") or "").strip():
        raise RuntimeError("OPENAI_API_KEY is not set")

    graph_dict, topic = load_graph_dict_from_hf(args.dataset, args.split, args.hf_index)
    graph = Graph(graph_dict)
    start_id = next(n["id"] for n in graph.graph_dict["nodes"] if n.get("is_start"))

    # Classifiers
    llm = ChatOpenAI(model=args.model, temperature=0)
    llm_classifier = LLMIntentClassifier(llm)

    toolsuggest_classifier = None
    if args.mode == "toolsuggest":
        client = build_trained_toolsuggest_client(
            graph_dict=graph_dict,
            topic=topic,
            repo_path=args.repo_path,
            collection=args.collection,
            ai_preset=args.ai_preset,
            formatter_max_len=args.formatter_max_len,
            seed=args.seed,
        )
        toolsuggest_classifier = ToolSuggestIntentClassifier(client, topic=topic)

    deps = Deps(
        graph=graph,
        topic=topic,
        current_node_id=int(start_id),
        mode=args.mode,
        llm_classifier=llm_classifier,
        toolsuggest_classifier=toolsuggest_classifier,
    )

    # Demo message: take an outgoing edge utterance from start node.
    edges = graph.get_edges_by_source(int(start_id))
    if not edges:
        raise RuntimeError("Start node has no outgoing edges")
    e = random.Random(args.seed).choice(edges)
    user_text = (e.get("utterances") or [""])[0]
    assistant_text = _node_utterance(graph, int(start_id), seed=args.seed)

    agent = build_agent(args.model)

    # Run once: agent will call the tool and return a structured SystemStep
    result = agent.run_sync(
        f"Assistant last message: {assistant_text}\nUser message: {user_text}",
        deps=deps,
    )
    print(result.output.model_dump_json(indent=2))


if __name__ == "__main__":
    main()

