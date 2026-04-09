from __future__ import annotations

import hashlib
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from dialog2graph import Graph


def _import_tool_suggest():
    try:
        from pydantic_ai.messages import ModelRequest, ModelResponse, UserPromptPart, TextPart
        from tool_suggest import LocalBackendConfig, ToolSuggestClient, ToolSuggestConfig
        from tool_suggest.models import Sample
        from tool_suggest.services.formatter import SampleFormatter
        from tool_suggest.services.repository import JSONFileRepository
        from tool_suggest.services.suggester import AutoIntentSuggester

        from autointent import OptimizationConfig
        from autointent.configs import OpenaiEmbeddingConfig

    except Exception as e:  # pragma: no cover
        raise ImportError(
            "tool-suggest/autointent dependencies are missing.\n"
            "Install with:\n"
            "  uv sync --extra toolsuggest\n"
            "and ensure you have SSH access to the tool-suggest repo."
        ) from e

    def user_msg(text: str) -> ModelRequest:
        return ModelRequest(parts=[UserPromptPart(content=text)])

    def assistant_msg(text: str) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content=text)])

    return {
        "ToolSuggestClient": ToolSuggestClient,
        "ToolSuggestConfig": ToolSuggestConfig,
        "LocalBackendConfig": LocalBackendConfig,
        "JSONFileRepository": JSONFileRepository,
        "SampleFormatter": SampleFormatter,
        "AutoIntentSuggester": AutoIntentSuggester,
        "OptimizationConfig": OptimizationConfig,
        "OpenaiEmbeddingConfig": OpenaiEmbeddingConfig,
        "Sample": Sample,
        "user_msg": user_msg,
        "assistant_msg": assistant_msg,
    }


def make_intent_id(edge: dict[str, Any], source_label: str, target_label: str) -> str:
    """
    Stable ASCII-safe tool id for tool-suggest / autointent.

    (Avoid ':' / '->'-heavy strings; keep ids filesystem/log-friendly.)
    """
    key = f"{edge['source']}|{edge['target']}|{source_label}|{target_label}".encode("utf-8")
    h = hashlib.md5(key).hexdigest()[:12]
    return f"i_{int(edge['source'])}_{int(edge['target'])}_{h}"


def _truncate(s: str, max_chars: int) -> str:
    s = s.strip()
    if len(s) <= max_chars:
        return s
    return s[: max_chars - 1] + "…"


def build_samples_from_graph(
    graph_dict: dict[str, Any],
    *,
    topic: str = "",
    seed: int = 0,
    include_state_hint: bool = True,
    include_assistant_utterance: bool = True,
    per_edge_utterance_limit: int | None = None,
    min_examples_per_intent: int | None = None,
    max_topic_chars: int = 512,
    max_node_utt_chars: int = 1500,
    max_user_utt_chars: int = 1500,
) -> list[Any]:
    """
    Convert a dialog graph into tool-suggest Samples:
    context = [assistant(state hint?), assistant(node utterance?), user(edge utterance)]
    tools = [intent_id]
    """
    ts = _import_tool_suggest()
    Sample = ts["Sample"]
    user_msg = ts["user_msg"]
    assistant_msg = ts["assistant_msg"]

    g = Graph(graph_dict)
    rng = random.Random(seed)
    out: list[Any] = []

    for e in g.graph_dict["edges"]:
        src = g.get_nodes_by_id(int(e["source"]))
        tgt = g.get_nodes_by_id(int(e["target"]))
        if src is None or tgt is None:
            continue
        src_label = str(src.get("label", src["id"]))
        tgt_label = str(tgt.get("label", tgt["id"]))
        intent_id = make_intent_id(e, src_label, tgt_label)

        utts: list[str] = list(e.get("utterances") or [])
        if per_edge_utterance_limit is not None:
            rng.shuffle(utts)
            utts = utts[: per_edge_utterance_limit]

        src_utts = list(src.get("utterances") or [])
        # If autointent requires >=N examples per intent, we can oversample each edge's
        # utterances by varying assistant response examples (when available).
        repeats = 1
        if min_examples_per_intent is not None and min_examples_per_intent > 0:
            base = max(1, len(utts))
            repeats = max(1, math.ceil(min_examples_per_intent / base))

        for u in utts:
            u = _truncate((u or "").strip(), max_user_utt_chars)
            if not u:
                continue
            for _ in range(repeats):
                src_utt = rng.choice(src_utts) if src_utts else f"[{src_label}]"
                ctx: list[Any] = []
                if include_state_hint:
                    ctx.append(assistant_msg(f"[graph_state] {src_label}"))
                    if topic:
                        ctx.append(
                            assistant_msg(f"[topic] {_truncate(topic, max_topic_chars)}")
                        )
                if include_assistant_utterance:
                    ctx.append(assistant_msg(_truncate(str(src_utt), max_node_utt_chars)))
                ctx.append(user_msg(u))
                out.append(
                    Sample(
                        context=ctx,
                        tools=[intent_id],
                        data={
                            "source": int(e["source"]),
                            "target": int(e["target"]),
                            "source_label": src_label,
                            "target_label": tgt_label,
                        },
                        parent_context=None,
                    )
                )

    return out


@dataclass(frozen=True)
class Split:
    train: list[Any]
    dev: list[Any]


def split_samples(samples: list[Any], *, seed: int = 0, dev_ratio: float = 0.2) -> Split:
    rng = random.Random(seed)
    if not samples:
        return Split(train=[], dev=[])
    idx = list(range(len(samples)))
    rng.shuffle(idx)
    n_dev = int(round(len(samples) * dev_ratio))
    # Ensure non-empty train split whenever possible (autointent needs train samples).
    n_dev = max(0, min(n_dev, len(samples) - 1))
    if len(samples) > 1 and n_dev == 0:
        n_dev = 1
    dev_i = set(idx[:n_dev])
    train: list[Any] = []
    dev: list[Any] = []
    for i, s in enumerate(samples):
        (dev if i in dev_i else train).append(s)
    return Split(train=train, dev=dev)


async def train_autointent_on_graph(
    *,
    graph_dict: dict[str, Any],
    topic: str,
    repo_path: str,
    collection_name: str,
    ai_preset: str = "classic-light",
    multilabel: bool = False,
    seed: int = 0,
    dev_ratio: float = 0.2,
    chunk_size: int = 200,
    env_file: str = ".env",
    reset_repo: bool = True,
    formatter_max_len: int = 8000,
) -> dict[str, float]:
    """
    End-to-end:
    - build samples from graph edges
    - record train split into JSONFileRepository
    - train AutoIntentSuggester
    - eval top1/top5 on dev split
    """
    ts = _import_tool_suggest()
    ToolSuggestClient = ts["ToolSuggestClient"]
    ToolSuggestConfig = ts["ToolSuggestConfig"]
    LocalBackendConfig = ts["LocalBackendConfig"]
    JSONFileRepository = ts["JSONFileRepository"]
    SampleFormatter = ts["SampleFormatter"]
    AutoIntentSuggester = ts["AutoIntentSuggester"]
    OptimizationConfig = ts["OptimizationConfig"]
    OpenaiEmbeddingConfig = ts["OpenaiEmbeddingConfig"]

    load_dotenv(env_file, override=False)
    if not (os.environ.get("OPENAI_API_KEY") or "").strip():
        raise RuntimeError("OPENAI_API_KEY is not set (check .env / env vars)")
    # OPENAI_BASE_URL can be optional for real OpenAI; for proxies it must be set.

    repo_file = Path(repo_path)
    repo_file.parent.mkdir(parents=True, exist_ok=True)
    if reset_repo and repo_file.exists():
        repo_file.unlink()

    repository = JSONFileRepository(repo_file, collection_name=collection_name)

    config = OptimizationConfig.from_preset(ai_preset)
    config.embedder_config = OpenaiEmbeddingConfig()
    suggester = AutoIntentSuggester(
        formatter=SampleFormatter(max_len=formatter_max_len),
        config=config,
        multilabel=multilabel,
    )
    client = ToolSuggestClient(
        ToolSuggestConfig(
            collection_name=collection_name,
            local_backend=LocalBackendConfig(repository=repository, suggester=suggester, selector=None),
        )
    )

    min_per_intent = getattr(config.data_config, "examples_per_intent", None)
    samples = build_samples_from_graph(
        graph_dict,
        topic=topic,
        seed=seed,
        min_examples_per_intent=min_per_intent,
    )
    if not samples:
        raise ValueError("No training samples were built from the graph (empty edges/utterances).")
    split = split_samples(samples, seed=seed, dev_ratio=dev_ratio)
    if not split.train:
        raise ValueError("Train split is empty; decrease --dev-ratio or use a larger graph.")

    # record train
    buf: list[Any] = []
    for s in split.train:
        buf.append(s)
        if len(buf) >= chunk_size:
            await client.record_bulk(buf, wait=True)
            buf.clear()
    if buf:
        await client.record_bulk(buf, wait=True)

    await client.train()

    # eval dev
    top1 = 0
    top5 = 0
    n = 0
    for s in split.dev:
        sugg = await client.suggest(context=s.context, top_k=5)
        pred = [x.id for x in sugg]
        gt = set(getattr(s, "tools", []) or [])
        n += 1
        if pred and pred[0] in gt:
            top1 += 1
        if any(p in gt for p in pred):
            top5 += 1

    return {
        "n": float(n),
        "top1": (top1 / n if n else 0.0),
        "top5": (top5 / n if n else 0.0),
        "toolset_size": float(len(await client.get_toolset())),
    }


def dump_label_map_from_graph(graph_dict: dict[str, Any], out_path: str) -> None:
    """Save mapping intent_id -> edge metadata for later inference."""
    g = Graph(graph_dict)
    mapping: dict[str, Any] = {}
    for e in g.graph_dict["edges"]:
        src = g.get_nodes_by_id(int(e["source"]))
        tgt = g.get_nodes_by_id(int(e["target"]))
        if src is None or tgt is None:
            continue
        src_label = str(src.get("label", src["id"]))
        tgt_label = str(tgt.get("label", tgt["id"]))
        iid = make_intent_id(e, src_label, tgt_label)
        mapping[iid] = {
            "intent_id": iid,
            "source": int(e["source"]),
            "target": int(e["target"]),
            "source_label": src_label,
            "target_label": tgt_label,
            "edge_utterances": list(e.get("utterances") or []),
        }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)

