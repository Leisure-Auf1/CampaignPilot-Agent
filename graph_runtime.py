"""Zero-dependency StateGraph runtime compatible with LangGraph's compile/invoke API.

Eliminates external dependency on host-local runtime directories so the packaged
candidate archive runs standalone anywhere with standard Python.
"""
from typing import Any, Callable

START = "__start__"
END = "__end__"


class _CompiledGraph:
    def __init__(
        self,
        nodes: dict[str, Callable[[dict[str, Any]], dict[str, Any]]],
        edges: dict[str, str],
        cond_edges: dict[str, tuple[Callable[[dict[str, Any]], str], set[str] | None]],
    ):
        self._nodes = nodes
        self._edges = edges
        self._cond_edges = cond_edges

    def invoke(self, initial_state: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
        limit = int((config or {}).get("recursion_limit", 32))
        state = dict(initial_state)
        cur = self._edges.get(START)
        steps = 0
        while cur and cur != END:
            steps += 1
            if steps > limit:
                raise RuntimeError(f"Graph recursion limit ({limit}) exceeded at node {cur!r}")
            fn = self._nodes[cur]
            update = fn(state)
            if isinstance(update, dict):
                state.update(update)
            if cur in self._cond_edges:
                router, allowed = self._cond_edges[cur]
                nxt = router(state)
                if allowed is not None and nxt not in allowed:
                    raise ValueError(f"Router from {cur!r} returned disallowed target {nxt!r}")
                cur = nxt
            else:
                cur = self._edges.get(cur, END)
        return state


class StateGraph:
    def __init__(self, _state_schema: Any = None):
        self._nodes: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {}
        self._edges: dict[str, str] = {}
        self._cond_edges: dict[str, tuple[Callable[[dict[str, Any]], str], set[str] | None]] = {}

    def add_node(self, name: str, fn: Callable[[dict[str, Any]], dict[str, Any]]):
        self._nodes[name] = fn

    def add_edge(self, src: str, dst: str):
        self._edges[src] = dst

    def add_conditional_edges(
        self,
        src: str,
        router: Callable[[dict[str, Any]], str],
        targets: list[str] | dict[str, str] | None = None,
    ):
        if isinstance(targets, dict):
            allowed = set(targets.values())
            def _mapped(s, _r=router, _m=targets):
                return _m[_r(s)]
            self._cond_edges[src] = (_mapped, allowed)
        else:
            allowed = set(targets) if targets is not None else None
            self._cond_edges[src] = (router, allowed)

    def compile(self) -> _CompiledGraph:
        return _CompiledGraph(dict(self._nodes), dict(self._edges), dict(self._cond_edges))
