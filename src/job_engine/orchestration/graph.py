"""Typed in-process state graph with explicit edges and conditional routing."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TypeVar

from job_engine.orchestration.models import GRAPH_END

S = TypeVar("S")
NodeFn = Callable[[S], Awaitable[S]]
Router = Callable[[S], str]


class GraphDefinitionError(ValueError):
    """Raised when a graph is missing a node, edge, or entry point."""


class StateGraph[S]:
    """Minimal durable-friendly graph: nodes, edges, and conditional routers."""

    def __init__(self, *, entry: str) -> None:
        self.entry = entry
        self._nodes: dict[str, NodeFn[S]] = {}
        self._edges: dict[str, str] = {}
        self._routers: dict[str, Router[S]] = {}

    def add_node(self, name: str, fn: NodeFn[S]) -> None:
        """Register one async node."""
        if not name.strip():
            raise GraphDefinitionError("node name must not be empty")
        self._nodes[name] = fn

    def add_edge(self, source: str, target: str) -> None:
        """Connect `source` to a single successor."""
        self._require_known(source)
        if target != GRAPH_END:
            self._require_known(target)
        self._edges[source] = target

    def add_conditional_edges(self, source: str, router: Router[S]) -> None:
        """Route `source` with a typed function of the current state."""
        self._require_known(source)
        self._routers[source] = router

    def next_node(self, current: str, state: S) -> str:
        """Return the successor of `current` for `state`."""
        router = self._routers.get(current)
        if router is not None:
            target = router(state)
            if target != GRAPH_END and target not in self._nodes:
                raise GraphDefinitionError(f"router returned unknown node: {target}")
            return target
        if current not in self._edges:
            raise GraphDefinitionError(f"node {current} has no outgoing edge")
        return self._edges[current]

    def node(self, name: str) -> NodeFn[S]:
        """Return the registered node function."""
        self._require_known(name)
        return self._nodes[name]

    def nodes(self) -> tuple[str, ...]:
        """Return registered node names in insertion order."""
        return tuple(self._nodes)

    def edges(self) -> dict[str, str]:
        """Return unconditional edges."""
        return dict(self._edges)

    def conditional_nodes(self) -> tuple[str, ...]:
        """Return nodes that use a router."""
        return tuple(self._routers)

    def _require_known(self, name: str) -> None:
        if name not in self._nodes:
            raise GraphDefinitionError(f"unknown node: {name}")
