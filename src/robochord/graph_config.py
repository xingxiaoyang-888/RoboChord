"""Compile data-only graph recipes. Python callbacks come from explicit bindings."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from functools import partial
from typing import Any

from ._schema import _section, _string
from .contracts import Action, ContractError, Request, State
from .graph import GraphContext, GraphHarness, GraphNode, validate_name
from .hierarchy import _DELEGATE
from .validation import ActionSpace, positive


def check_graph(harness: State, models: Mapping[str, Any]) -> None:
    _section(harness, "harness", "type nodes start", "max_hops")
    positive(harness.get("max_hops", 32), "max_hops")
    nodes, start = harness["nodes"], harness["start"]
    if not isinstance(nodes, dict) or not nodes:
        raise ValueError("Expected a nonempty mapping of graph nodes")
    validate_name(start)
    if start not in nodes:
        raise ValueError("Unknown graph start node")
    edges: dict[str, list[str]] = {}
    # Local callbacks can jump to any named node. Check all explicit references first.
    for name, spec in nodes.items():
        validate_name(name)
        path = f"harness.nodes.{name}"
        if not isinstance(spec, dict):
            raise ValueError(f"Expected a mapping for {path}")
        kind = spec.get("type")
        edges[name] = []
        if kind == "branch":
            _section(spec, path, "type field equals then otherwise")
            _string(spec["field"], path + ".field")
            edges[name] = [spec["then"], spec["otherwise"]]
        elif kind == "act":
            _section(spec, path, "type action", "arguments from_state")
            _string(spec["action"], path + ".action")
            for field in ("arguments", "from_state"):
                if not isinstance(spec.get(field, {}), dict):
                    raise ValueError(f"{path}.{field} must be a mapping")
            for key, source in spec.get("from_state", {}).items():
                _string(key, path + ".from_state")
                _string(source, path + ".from_state")
                if key in spec.get("arguments", {}):
                    raise ValueError("An argument cannot have both a constant and a state source")
        elif kind in ("propose", "delegate"):
            if kind == "delegate":
                _section(spec, path, "type model next", "instruction")
                edges[name] = [spec["next"]]
            else:
                _section(spec, path, "type model", "chunk instruction save_as next")
                positive(spec.get("chunk", 1), path + ".chunk")
                if ("save_as" in spec) != ("next" in spec):
                    raise ValueError("A nonterminal proposal requires both save_as and next")
                if "save_as" in spec:
                    validate_name(spec["save_as"])
                    if spec["save_as"] == "subgoal":
                        raise ValueError("subgoal is reserved for delegated instructions")
                    edges[name] = [spec["next"]]
            validate_name(spec["model"])
            if spec["model"] not in models:
                raise ValueError(f"Unknown model at {path}")
            model = models[spec["model"]]
            if model.get("mode") == "text" and "save_as" not in spec:
                raise ValueError("Text replies require an intermediate proposal with save_as")
            if kind == "delegate" and model["provider"] in ("demo", "zero", "vla"):
                raise ValueError("Delegate requires a tool-calling model or local planner")
            if "instruction" in spec:
                _string(spec["instruction"], path + ".instruction")
        elif kind == "local":
            _section(spec, path, "type name")
            _string(spec["name"], path + ".name")
        else:
            raise ValueError(f"Unknown node type at {path}")
        for target in edges[name]:
            validate_name(target)
            if target not in nodes:
                raise ValueError(f"Unknown next node at {path}")

    seen: set[str] = set()
    todo = [start]
    while todo:
        current = todo.pop()
        if current in seen:
            continue
        if nodes[current]["type"] == "local":
            # A reachable callback may emit actions or jump to any registered node.
            return
        seen.add(current)
        todo.extend(edges[current])
    if seen != set(nodes):
        raise ValueError("Unreachable graph node")
    if all(edges[node] for node in seen):
        raise ValueError("Graph needs a terminal action node")


def _read(state: State, key: str) -> Any:
    if key not in state:
        raise ContractError(f"Missing observation field {key}")
    return deepcopy(state[key])


def _run(spec: State, ctx: GraphContext) -> str | Sequence[Action]:
    kind = spec["type"]
    state = ctx.turn.observation.state
    if kind == "branch":
        actual, expected = _read(state, spec["field"]), spec["equals"]
        match = type(actual) is type(expected) and actual == expected
        return spec["then"] if match else spec["otherwise"]
    if kind == "act":
        args = deepcopy(spec.get("arguments", {}))
        for key, source in spec.get("from_state", {}).items():
            args[key] = _read(state, source)
        return [Action(spec["action"], args)]
    turn = replace(ctx.turn, task=ctx.scratch.get("subgoal", ctx.turn.task))
    if kind == "delegate":
        turn = replace(turn, tools=(deepcopy(_DELEGATE),))
    limit = min(turn.remaining, spec.get("chunk", 1))
    request = Request(turn, limit, instruction=spec.get("instruction", ""))
    reply = ctx.ask(spec["model"], request)
    if kind == "delegate":
        ActionSpace((_DELEGATE,)).check(reply, 1)
        ctx.scratch["subgoal"] = reply[0].arguments["instruction"]
        return spec["next"]
    if "save_as" in spec:
        ctx.scratch[spec["save_as"]] = reply
        return spec["next"]
    ActionSpace(turn.tools).check(reply, limit)
    return reply


def build_graph(harness: State, bind: Callable[[str], Any]) -> GraphHarness:
    nodes: dict[str, GraphNode] = {}
    for name, spec in harness["nodes"].items():
        nodes[name] = (
            bind(spec["name"]) if spec["type"] == "local" else partial(_run, deepcopy(spec))
        )
    return GraphHarness(nodes, start=harness["start"], max_hops=harness.get("max_hops", 32))
