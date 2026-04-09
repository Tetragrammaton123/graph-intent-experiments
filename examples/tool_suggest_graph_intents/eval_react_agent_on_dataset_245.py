"""
Evaluate a ReAct-style PydanticAI agent on a labeled dataset (graph 245).

Goal:
  - Baseline that includes "agent overhead" (LLM reasoning + tool call)
  - While keeping intent classification encapsulated in a single tool:
      @agent.tool classify_intent(ctx: RunContext, ...)  -> uses ctx.deps
      @agent.instructions(ctx: RunContext, ...)          -> dynamic candidates/state

Compare modes:
  - --mode toolsuggest : tool uses tool-suggest AutoIntent
  - --mode llm         : tool uses LLM baseline ranking among outgoing edges

Run:
  uv run python examples/tool_suggest_graph_intents/eval_react_agent_on_dataset_245.py --mode toolsuggest
  uv run python examples/tool_suggest_graph_intents/eval_react_agent_on_dataset_245.py --mode llm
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
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIModel

from dialog2graph import Graph
from dialog2graph.intent_classification.intent_classifier import LLMIntentClassifier, ToolSuggestIntentClassifier
from dialog2graph.intent_classification.tool_suggest_autointent import make_intent_id
from dialog2graph.simulation.two_agent import load_graph_dict_from_hf


Mode = Literal["toolsuggest", "llm"]


def _default_dataset_jsonl() -> str:
    """Prefer this repo’s data/, else sibling ../dialog2graph/data/ (typical layout for review repo)."""
    here = Path(__file__).resolve().parent
    review_root = here.parents[2]  # .../graph-intent-experiments
    sibling = review_root.parent / "dialog2graph" / "data" / "tool_suggest_graph_intents" / "d245_samples.jsonl"
    local = review_root / "data" / "tool_suggest_graph_intents" / "d245_samples.jsonl"
    if local.is_file():
        return str(local)
    if sibling.is_file():
        return str(sibling)
    return "data/tool_suggest_graph_intents/d245_samples.jsonl"


def _default_repo_path() -> str:
    return str(Path(_default_dataset_jsonl()).resolve().parent / "repo_react_eval.json")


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


def _candidate_block(graph: Graph, source_node_id: int) -> str:
    """Pretty block for @agent.instructions with ids + examples."""
    src_label = _node_label(graph, source_node_id)
    edges = graph.get_edges_by_source(source_node_id)
    if not edges:
        return "(no outgoing edges)"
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
    return "\n".join(lines)


def _llm_rank_intents(
    *,
    llm: ChatOpenAI,
    graph: Graph,
    topic: str,
    source_node_id: int,
    assistant_text: str,
    user_text: str,
    k: int,
) -> list[str]:
    """Ask LLM to return up to k ids (one per line)."""
    src_label = _node_label(graph, source_node_id)
    edges = graph.get_edges_by_source(source_node_id)
    if not edges:
        return []

    options: list[str] = []
    for e in edges:
        tgt_label = _node_label(graph, int(e["target"]))
        iid = make_intent_id(e, src_label, tgt_label)
        ex = e.get("utterances") or []
        ex_lines = "\n".join(f"    - {x}" for x in ex[:5]) if ex else "    - (none)"
        options.append(
            f"- id: {iid}\n"
            f"  target_state: {tgt_label}\n"
            f"  example_user_utterances:\n{ex_lines}"
        )

    prompt = (
        "You are an intent classifier inside a fixed dialog graph.\n"
        f"Return the TOP {k} most likely intent ids from the candidates.\n"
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
    uniq: list[str] = []
    for x in lines:
        if x not in uniq:
            uniq.append(x)
    # keep only ids that are actually outgoing from this node
    allowed = {
        make_intent_id(e, src_label, _node_label(graph, int(e["target"])))
        for e in edges
    }
    uniq = [x for x in uniq if x in allowed]
    return uniq[:k]


class AgentIntentResult(BaseModel):
    top_intent_ids: list[str] = Field(default_factory=list)
    tool_latency_s: float = Field(ge=0, default=0.0)
    tool_backend: str = ""


@dataclass
class Deps:
    graph: Graph
    topic: str
    mode: Mode
    top_k: int
    # tool implementations
    llm_tool: ChatOpenAI
    llm_classifier: LLMIntentClassifier
    toolsuggest_classifier: ToolSuggestIntentClassifier | None
    # current example (passed via deps so tool can read it from ctx)
    source_node_id: int
    assistant_text: str
    user_text: str


def build_agent(model_name: str) -> Agent[Deps, AgentIntentResult]:
    agent: Agent[Deps, AgentIntentResult] = Agent(
        model=OpenAIModel(model_name),
        output_type=AgentIntentResult,
        deps_type=Deps,
    )

    @agent.instructions
    def _instructions(ctx: RunContext[Deps]) -> str:
        g = ctx.deps.graph
        src_id = int(ctx.deps.source_node_id)
        label = _node_label(g, src_id)
        return (
            "You are a ReAct-style agent.\n"
            "Your job is to classify the user's intent among outgoing edges of the current node.\n"
            "You MUST call the `classify_intent` tool exactly once.\n"
            "Then return its output as the final JSON result.\n\n"
            f"Topic: {ctx.deps.topic}\n"
            f"Current node_id: {src_id}\n"
            f"Current state label: {label}\n"
            f"Assistant last message: {ctx.deps.assistant_text}\n"
            f"User message: {ctx.deps.user_text}\n"
            "Candidates:\n"
            f"{_candidate_block(g, src_id)}\n"
        )

    @agent.tool
    def classify_intent(ctx: RunContext[Deps]) -> AgentIntentResult:
        t0 = time.perf_counter()
        if ctx.deps.mode == "toolsuggest":
            if ctx.deps.toolsuggest_classifier is None:
                raise RuntimeError("toolsuggest_classifier is not initialized")
            pred = ctx.deps.toolsuggest_classifier.predict(
                graph=ctx.deps.graph,
                topic=ctx.deps.topic,
                source_node_id=int(ctx.deps.source_node_id),
                assistant_text=str(ctx.deps.assistant_text),
                user_text=str(ctx.deps.user_text),
                top_k=int(ctx.deps.top_k),
            )
            dt = time.perf_counter() - t0
            # tool-suggest wrapper returns only top1, so we expose it as list[1]
            return AgentIntentResult(top_intent_ids=[pred.intent_id] if pred.intent_id else [], tool_latency_s=dt, tool_backend="toolsuggest")

        # llm mode: ranked top_k in one call
        top_ids = _llm_rank_intents(
            llm=ctx.deps.llm_tool,
            graph=ctx.deps.graph,
            topic=ctx.deps.topic,
            source_node_id=int(ctx.deps.source_node_id),
            assistant_text=str(ctx.deps.assistant_text),
            user_text=str(ctx.deps.user_text),
            k=int(ctx.deps.top_k),
        )
        dt = time.perf_counter() - t0
        return AgentIntentResult(top_intent_ids=top_ids, tool_latency_s=dt, tool_backend="llm")

    return agent


def _topk_hit(gold: str, pred_ids: list[str], k: int) -> bool:
    return gold in (pred_ids[:k] if pred_ids else [])


async def main_async() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-file", type=str, default=".env")
    ap.add_argument("--dataset", type=str, default="voorhs/d2g_generated")
    ap.add_argument("--split", type=str, default="train")
    ap.add_argument("--hf-index", type=int, default=245)
    ap.add_argument("--hf-offline", action="store_true", help="Set HF offline env vars (use cache).")

    ap.add_argument("--data", type=str, default=_default_dataset_jsonl())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-ratio", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--max-test", type=int, default=0)
    ap.add_argument("--min-train-samples", type=int, default=200)

    ap.add_argument("--mode", choices=("toolsuggest", "llm"), default="toolsuggest")
    ap.add_argument("--agent-model", type=str, default="gpt-4o-mini")
    ap.add_argument("--llm-model", type=str, default="gpt-4o-mini")

    ap.add_argument("--repo-path", type=str, default=_default_repo_path())
    ap.add_argument("--collection", type=str, default="d245_react_eval")
    ap.add_argument("--ai-preset", type=str, default="classic-light")
    ap.add_argument("--formatter-max-len", type=int, default=8000)
    args = ap.parse_args()

    if args.hf_offline:
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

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
    if args.max_test and args.max_test > 0:
        test_rows = test_rows[: args.max_test]

    llm_tool = ChatOpenAI(model=args.llm_model, temperature=0)
    llm_classifier = LLMIntentClassifier(llm_tool)

    toolsuggest_classifier = None
    if args.mode == "toolsuggest":
        if len(train_rows) < args.min_train_samples:
            raise RuntimeError(
                f"Train split too small for autointent stratification: {len(train_rows)} < {args.min_train_samples}. "
                "Generate more samples (increase --min-per-intent)."
            )

        # Train tool-suggest on train_rows (same as eval_classifiers_on_dataset_245.py)
        from tool_suggest import LocalBackendConfig, ToolSuggestClient, ToolSuggestConfig
        from tool_suggest.models import Sample
        from tool_suggest.services.formatter import SampleFormatter
        from tool_suggest.services.repository.json_file import JSONFileRepository
        from tool_suggest.services.suggester import AutoIntentSuggester
        from autointent import OptimizationConfig
        from autointent.configs import OpenaiEmbeddingConfig
        from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart

        def user_msg(text: str) -> ModelRequest:
            return ModelRequest(parts=[UserPromptPart(content=text)])

        def assistant_msg(text: str) -> ModelResponse:
            return ModelResponse(parts=[TextPart(content=text)])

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
            src_node = int(r["source_node_id"])
            src_label = str(r.get("source_label") or _node_label(graph, src_node))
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
        toolsuggest_classifier = ToolSuggestIntentClassifier(client, topic=topic)

    agent = build_agent(args.agent_model)

    hits1 = 0
    hitsk = 0
    agent_lat: list[float] = []
    tool_lat: list[float] = []

    for r in test_rows:
        gold = str(r["gold_intent_id"])
        deps = Deps(
            graph=graph,
            topic=topic,
            mode=args.mode,
            top_k=int(args.top_k),
            llm_tool=llm_tool,
            llm_classifier=llm_classifier,
            toolsuggest_classifier=toolsuggest_classifier,
            source_node_id=int(r["source_node_id"]),
            assistant_text=str(r["assistant_text"]),
            user_text=str(r["user_text"]),
        )

        t0 = time.perf_counter()
        res = await agent.run("Classify intent.", deps=deps)
        agent_lat.append(time.perf_counter() - t0)
        tool_lat.append(float(res.output.tool_latency_s))

        pred_ids = list(res.output.top_intent_ids or [])
        hits1 += int(_topk_hit(gold, pred_ids, 1))
        hitsk += int(_topk_hit(gold, pred_ids, int(args.top_k)))

    n = len(test_rows)
    report = {
        "graph_index": args.hf_index,
        "topic": topic,
        "mode": args.mode,
        "n_total": len(rows),
        "n_train": len(train_rows),
        "n_test": n,
        "metrics": {
            "top1": hits1 / n if n else 0.0,
            f"top{args.top_k}": hitsk / n if n else 0.0,
        },
        "latency_s": {
            "agent_avg": (sum(agent_lat) / len(agent_lat) if agent_lat else None),
            "agent_p50": (statistics.median(agent_lat) if agent_lat else None),
            "tool_avg": (sum(tool_lat) / len(tool_lat) if tool_lat else None),
            "tool_p50": (statistics.median(tool_lat) if tool_lat else None),
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()

