from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol

from dialog2graph import Graph
from dialog2graph.intent_classification.tool_suggest_autointent import make_intent_id


@dataclass(frozen=True)
class IntentPrediction:
    intent_id: str
    latency_s: float
    meta: dict[str, Any]


class IntentClassifier(Protocol):
    def predict(
        self,
        *,
        graph: Graph,
        topic: str,
        source_node_id: int,
        assistant_text: str,
        user_text: str,
        top_k: int = 5,
    ) -> IntentPrediction: ...


class LLMIntentClassifier:
    """LLM-only intent classifier (baseline)."""

    def __init__(self, llm: Any) -> None:
        self.llm = llm

    def predict(
        self,
        *,
        graph: Graph,
        topic: str,
        source_node_id: int,
        assistant_text: str,
        user_text: str,
        top_k: int = 5,
    ) -> IntentPrediction:
        t0 = time.perf_counter()
        src = graph.get_nodes_by_id(source_node_id) or {}
        src_label = str(src.get("label", source_node_id))

        edges = graph.get_edges_by_source(source_node_id)
        if not edges:
            return IntentPrediction(intent_id="", latency_s=time.perf_counter() - t0, meta={})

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

        out = self.llm.invoke(prompt)
        pred = str(getattr(out, "content", out)).strip().strip("`").strip().strip('"').strip("'")
        return IntentPrediction(
            intent_id=pred,
            latency_s=time.perf_counter() - t0,
            meta={"candidates": len(edges)},
        )


class ToolSuggestIntentClassifier:
    """tool-suggest client wrapper (AutoIntent)."""

    def __init__(self, client: Any, *, topic: str) -> None:
        self.client = client
        self.topic = topic

        from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart

        self._ModelRequest = ModelRequest
        self._ModelResponse = ModelResponse
        self._TextPart = TextPart
        self._UserPromptPart = UserPromptPart

    def _user_msg(self, text: str) -> Any:
        return self._ModelRequest(parts=[self._UserPromptPart(content=text)])

    def _assistant_msg(self, text: str) -> Any:
        return self._ModelResponse(parts=[self._TextPart(content=text)])

    def predict(
        self,
        *,
        graph: Graph,
        topic: str,
        source_node_id: int,
        assistant_text: str,
        user_text: str,
        top_k: int = 5,
    ) -> IntentPrediction:
        t0 = time.perf_counter()
        src = graph.get_nodes_by_id(source_node_id) or {}
        src_label = str(src.get("label", source_node_id))

        ctx = [
            self._assistant_msg(f"[graph_state] {src_label}"),
            self._assistant_msg(f"[topic] {topic or self.topic}"),
            self._assistant_msg(assistant_text),
            self._user_msg(user_text),
        ]

        # tool-suggest is async; allow running in an event loop outside.
        import asyncio

        async def _call():
            sugg = await self.client.suggest(context=ctx, top_k=top_k)
            return [s.id for s in sugg]

        try:
            pred_ids = asyncio.run(_call())
        except RuntimeError:
            # already running loop (e.g. notebook)
            pred_ids = asyncio.get_event_loop().run_until_complete(_call())

        pred = pred_ids[0] if pred_ids else ""
        return IntentPrediction(
            intent_id=pred,
            latency_s=time.perf_counter() - t0,
            meta={"returned": len(pred_ids)},
        )

