"""
Fixed-graph simulation: system LLM at nodes, user LLM follows sampled edges (intents).

Requires OPENAI_API_KEY (or compatible endpoint) when using real LLMs. Use dry_run=True
to exercise graph logic without API calls.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage

from dialog2graph import Graph


def _find_start_node_id(graph: Graph) -> int:
    for node in graph.graph_dict["nodes"]:
        if node.get("is_start"):
            return node["id"]
    raise ValueError("Graph has no node with is_start=True")


def _invoke_text(llm: BaseChatModel, messages: list[SystemMessage | HumanMessage]) -> str:
    out = llm.invoke(messages)
    content = getattr(out, "content", out)
    if isinstance(content, str):
        return content.strip()
    return str(content).strip()


def load_graph_dict_from_hf(
    dataset_name: str = "voorhs/d2g_generated",
    split: str = "train",
    row_index: int = 0,
) -> tuple[dict[str, Any], str]:
    """Load one graph and topic from a Hugging Face dataset (``datasets`` package)."""
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise ImportError(
            "Install the `datasets` package (included in this project's dependencies)."
        ) from e

    ds = load_dataset(dataset_name, split=split)
    row = ds[row_index]
    graph = row["graph"]
    if isinstance(graph, str):
        graph = json.loads(graph)
    topic = row.get("topic", "")
    return graph, str(topic)


def load_graph_entry_from_json_file(
    path: str,
    index: int = 0,
) -> tuple[dict[str, Any], str]:
    """
    Load graph from a JSON file: either a list of ``{"graph": {...}, "topic": ...}``
    or a single ``{"graph": {...}}`` object.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        entry = data[index]
    else:
        entry = data
    graph = entry["graph"]
    topic = str(entry.get("topic", ""))
    return graph, topic


@dataclass
class SimulationResult:
    """Transcript and final graph state after :meth:`TwoAgentSimulator.run`."""

    messages: list[dict[str, Any]] = field(default_factory=list)
    final_node_id: int | None = None
    stopped_reason: str = ""


class TwoAgentSimulator:
    """
    Run: opening assistant turn at the start node, then repeat:
    sample outgoing edge → user message → move to target → assistant message.

    Stops when there are no outgoing edges from the current node or ``max_rounds``
    is reached.
    """

    def __init__(
        self,
        graph: Graph,
        topic: str,
        system_llm: BaseChatModel | None,
        user_llm: BaseChatModel | None,
        *,
        rng: random.Random | None = None,
        dry_run: bool = False,
        system_prompt_lang: str = "en",
    ) -> None:
        self.graph = graph
        self.topic = topic
        self.system_llm = system_llm
        self.user_llm = user_llm
        self.rng = rng or random.Random()
        self.dry_run = dry_run
        self.system_prompt_lang = system_prompt_lang

        if not dry_run and (system_llm is None or user_llm is None):
            raise ValueError("Pass system_llm and user_llm, or set dry_run=True")

    def _node_prompt_context(self, node_id: int) -> tuple[str, str]:
        node = self.graph.get_nodes_by_id(node_id)
        if node is None:
            raise ValueError(f"Missing node id={node_id}")
        label = str(node.get("label", ""))
        utts = node.get("utterances") or []
        examples = "\n".join(f"- {u}" for u in utts)
        return label, examples

    def _system_message(
        self,
        node_id: int,
        history_lines: list[str],
    ) -> str:
        label, examples = self._node_prompt_context(node_id)
        history = "\n".join(history_lines) if history_lines else "(none)"

        if self.dry_run:
            node = self.graph.get_nodes_by_id(node_id)
            assert node is not None
            utts = node.get("utterances") or []
            return utts[0] if utts else f"[{label}]"

        assert self.system_llm is not None
        if self.system_prompt_lang.lower().startswith("ru"):
            sys = (
                "Ты ассистент поддержки. Веди себя строго в рамках заданного состояния "
                "диалога. Не выходи за роль.\n"
                f"Имя состояния: {label}\n"
                f"Типичные реплики ассистента в этом состоянии:\n{examples}\n"
                f"История:\n{history}\n"
                "Напиши одну следующую реплику ассистента, кратко."
            )
        else:
            sys = (
                "You are the support assistant. Stay within the scripted dialog state.\n"
                f"State name: {label}\n"
                f"Example assistant lines for this state:\n{examples}\n"
                f"Conversation so far:\n{history}\n"
                "Write the next assistant message only, one short reply."
            )
        messages = [SystemMessage(content=sys)]
        return _invoke_text(self.system_llm, messages)

    def _user_message(
        self,
        edge: dict[str, Any],
        history_lines: list[str],
    ) -> str:
        intents = edge.get("utterances") or []
        intent_text = "\n".join(f"- {u}" for u in intents)
        history = "\n".join(history_lines) if history_lines else "(none)"

        if self.dry_run:
            return intents[0] if intents else "[user intent]"

        assert self.user_llm is not None
        if self.system_prompt_lang.lower().startswith("ru"):
            sys = (
                "Ты играешь пользователя. У тебя есть общая тема обращения.\n"
                f"Тема: {self.topic}\n"
                f"Следующий интент (примеры формулировок):\n{intent_text}\n"
                f"История:\n{history}\n"
                "Напиши одну короткую реплику пользователя, без пояснений."
            )
        else:
            sys = (
                "You play the customer. Follow the overall topic and the next intent.\n"
                f"Topic / situation: {self.topic}\n"
                f"Your next intent (example phrasings):\n{intent_text}\n"
                f"Conversation so far:\n{history}\n"
                "Write one short user message only, no explanation."
            )
        messages = [SystemMessage(content=sys)]
        return _invoke_text(self.user_llm, messages)

    def run(self, max_rounds: int = 20) -> SimulationResult:
        start_id = _find_start_node_id(self.graph)
        current = start_id
        history_lines: list[str] = []
        out: list[dict[str, Any]] = []

        opening = self._system_message(current, history_lines)
        out.append(
            {
                "role": "assistant",
                "node_id": current,
                "text": opening,
            }
        )
        history_lines.append(f"assistant: {opening}")

        rounds = 0
        reason = ""

        while rounds < max_rounds:
            edges = self.graph.get_edges_by_source(current)
            if not edges:
                reason = "no_outgoing_edges"
                return SimulationResult(
                    messages=out,
                    final_node_id=current,
                    stopped_reason=reason,
                )

            edge = self.rng.choice(edges)
            user_text = self._user_message(edge, history_lines)
            out.append(
                {
                    "role": "user",
                    "source_node_id": current,
                    "target_node_id": edge["target"],
                    "sampled_edge": edge,
                    "text": user_text,
                }
            )
            history_lines.append(f"user: {user_text}")

            current = int(edge["target"])
            assistant_text = self._system_message(current, history_lines)
            out.append(
                {
                    "role": "assistant",
                    "node_id": current,
                    "text": assistant_text,
                }
            )
            history_lines.append(f"assistant: {assistant_text}")

            rounds += 1

        return SimulationResult(
            messages=out,
            final_node_id=current,
            stopped_reason="max_rounds",
        )
