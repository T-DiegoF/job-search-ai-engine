"""Optional LangGraph compatibility boundary without a LangGraph dependency.

The in-repo `StateGraph` uses the same vocabulary LangGraph popularized:
named nodes, explicit edges, conditional routing, and interrupt-before-human
approval. This module exports that shape so a later adapter can wrap
LangGraph if a deployment wants its persistence runtime. CI stays on the
typed Python engine.
"""

from __future__ import annotations

from typing import Any

from job_engine.orchestration.graph import StateGraph
from job_engine.orchestration.models import GRAPH_END, DailyWorkflowState


def export_langgraph_spec(graph: StateGraph[DailyWorkflowState]) -> dict[str, Any]:
    """Return a LangGraph-like node/edge document for the daily pipeline."""
    return {
        "entry_point": graph.entry,
        "nodes": list(graph.nodes()),
        "edges": [{"source": source, "target": target} for source, target in graph.edges().items()],
        "conditional_edges": list(graph.conditional_nodes()),
        "interrupt_before": ["human_approval_gate"],
        "end": GRAPH_END,
        "state_schema": "DailyWorkflowState",
        "checkpointer": "workflow_step_checkpoints(run_id, step_key)",
    }


class LangGraphCompatAdapter:
    """Documented seam for an optional LangGraph runtime.

    Instantiating this adapter does not import LangGraph. Callers that want
    LangGraph can translate `export_langgraph_spec` into a `StateGraph` from
    that library and reuse the same node callables.
    """

    def __init__(self, graph: StateGraph[DailyWorkflowState]) -> None:
        self._graph = graph

    def spec(self) -> dict[str, Any]:
        """Return the compatibility document for this graph."""
        return export_langgraph_spec(self._graph)
