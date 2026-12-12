"""Named models and bounded, stateful decision graphs for custom harnesses."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any

from .contracts import Action, ContractError, Model, Request, State, Turn
from .validation import positive


def validate_name(name: str) -> None:
    """Restrict node and model identifiers that can appear in a public trace."""
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}", name):
        raise ContractError("Graph names must match [A-Za-z_][A-Za-z0-9_.-]{0,63}")


class ModelRouter:
    """Expose models with different reply types through a single budgeted interface."""

    def __init__(self, models: Mapping[str, Model[Any]]) -> None:
        if not isinstance(models, Mapping):
            raise ContractError("Expected a mapping of model names to adapters")
        self._models = dict(models)
        for name, model in self._models.items():
            validate_name(name)
            if not callable(getattr(model, "propose", None)):
                raise ContractError(f"Model {name} must implement propose(request)")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._models)

    @property
    def label(self) -> str:
        members = []
        for name, model in self._models.items():
            label = getattr(model, "label", None)
            if not isinstance(label, str) or not label:
                label = type(model).__name__
            members.append(f"{name}={label}")
        return f"ModelRouter({', '.join(members)})"

    def propose(self, request: Request) -> Any:
        validate_name(request.role)
        model = self._models.get(request.role)
        if model is None:
            raise ContractError("Unknown model alias in graph request")
        return model.propose(request)


@dataclass(frozen=True)
class GraphContext:
    """One decision's inputs, episode memory and temporary data shared by its nodes.

    Store arbitrary Python values in memory or scratch. Neither is recorded automatically.
    Each call to ask goes through the agent's normal model budget.
    """

    turn: Turn
    memory: State
    scratch: State
    _model: Model[Any] = field(repr=False)

    def ask(self, name: str, request: Request) -> Any:
        """Route a private copy of the request and return the adapter's native reply."""
        validate_name(name)
        if not isinstance(request, Request):
            raise ContractError("GraphContext.ask requires a Request")
        positive(request.max_actions, "max_actions")
        return self._model.propose(deepcopy(replace(request, role=name)))


GraphNode = Callable[[GraphContext], str | Sequence[Action]]


def _actions(name: str, result: object, limit: int) -> Sequence[Action]:
    # Agent validates native tool names, schemas and ranges before stepping.
    if (
        not isinstance(result, Sequence)
        or isinstance(result, (str, bytes, bytearray))
        or not 1 <= len(result) <= limit
        or any(not isinstance(a, Action) for a in result)
    ):
        raise ContractError(f"Graph node {name} must return a node name or 1..{limit} actions")
    return result


class GraphHarness:
    """Run trusted Python nodes until one emits a sequence of native actions.

    Every decision starts at the entry node with fresh scratch space. A node can
    return another node's name, including its own. The hop limit counts node
    invocations per decision, independently of model calls and simulator steps.
    """

    def __init__(self, nodes: Mapping[str, GraphNode], *, start: str, max_hops: int = 32) -> None:
        positive(max_hops, "max_hops")
        validate_name(start)
        if not isinstance(nodes, Mapping) or start not in nodes:
            raise ContractError("Graph start must name a registered node")
        self._nodes = dict(nodes)
        for name, node in self._nodes.items():
            validate_name(name)
            if not callable(node):
                raise ContractError(f"Graph node {name} must be callable")
        self.start = start
        self.max_hops = max_hops
        self.memory: State = {}
        self.last_path: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        return f"GraphHarness(start={self.start}, max_hops={self.max_hops})"

    def decide(self, turn: Turn, model: Model[Any]) -> Sequence[Action]:
        if not turn.history:
            # Existing references from the previous episode must stay isolated.
            self.memory = {}
        context = GraphContext(turn, self.memory, {}, model)
        path: list[str] = []
        name = self.start
        try:
            for _ in range(self.max_hops):
                path.append(name)
                result = self._nodes[name](context)
                if isinstance(result, str):
                    if result not in self._nodes:
                        raise ContractError(f"Graph node {name} selected an unknown node")
                    name = result
                    continue
                return _actions(name, result, turn.remaining)
            raise ContractError(f"Graph exhausted max_hops={self.max_hops} without actions")
        finally:
            self.last_path = tuple(path)
