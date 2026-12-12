"""Deterministic wiring checks. These policies use state and ignore natural language."""

from __future__ import annotations

import math

from ..contracts import Action, Request


def _control(values: list[float]) -> Action:
    return Action("control", {"values": values})


class ZeroPolicy:
    """Exercise a continuous interface with zeros. No task-solving objective."""

    def propose(self, request: Request) -> list[Action]:
        tool = request.turn.tools[0]
        if tool.name != "control":
            raise ValueError("ZeroPolicy requires a continuous control tool")
        dim = tool.parameters["properties"]["values"]["minItems"]
        return [_control([0.0] * dim) for _ in range(request.max_actions)]


def _sort(request: Request) -> list[Action]:
    state = request.turn.observation.state
    actions = []
    if state["held"] is not None:
        actions.append(Action("place", {"bin": state["held"]}))
    for color in state["blocks"]:
        actions.extend([Action("pick", {"block": color}), Action("place", {"bin": color})])
    return actions[: request.max_actions]


def _walk_to(current: list[float], target: list[float], grip: float, limit: int) -> list[Action]:
    delta = [b - a for a, b in zip(current, target, strict=True)]
    count = max(1, math.ceil(max(abs(x) for x in delta) / 0.04))
    values = [x / (0.05 * count) for x in delta] + [grip]
    return [_control(values.copy()) for _ in range(min(limit, count))]


def _pick(request: Request) -> list[Action]:
    """A simple feedback controller for Fetch. Close, lift, then transport."""
    turn = request.turn
    state = turn.observation.state
    hand = state["gripper_xyz"]
    block = state["block_xyz"]
    goal = state["desired_goal"]
    closed = sum(a.arguments["values"][-1] < 0 for a in turn.history)
    if not closed:
        if math.dist(hand[:2], block[:2]) > 0.009:
            return _walk_to(hand, [*block[:2], block[2] + 0.085], 1.0, request.max_actions)
        if abs(hand[2] - block[2]) > 0.007:
            return _walk_to(hand, block, 1.0, request.max_actions)
    if closed < 3:
        return [
            _control([0.0, 0.0, 0.0, -1.0]) for _ in range(min(3 - closed, request.max_actions))
        ]
    if closed < 6:
        return [
            _control([0.0, 0.0, 0.7, -1.0]) for _ in range(min(6 - closed, request.max_actions))
        ]
    if math.dist(block[:2], goal[:2]) > 0.028:
        return _walk_to(block, [*goal[:2], max(block[2], goal[2])], -1.0, request.max_actions)
    return _walk_to(block, goal, -1.0, request.max_actions)


class DemoPolicy:
    """Sort symbolic blocks or control Fetch and Panda presets with simple rules."""

    def propose(self, request: Request) -> list[Action]:
        state = request.turn.observation.state
        if "blocks" in state:
            return _sort(request)
        if state.get("environment") in ("FetchReach-v4", "PandaReach-v0"):
            return _walk_to(state["gripper_xyz"], state["desired_goal"], 0.0, request.max_actions)
        if state.get("environment") == "FetchPickAndPlace-v4":
            return _pick(request)
        raise ValueError(
            "DemoPolicy supports tabletop, reach and pick. Try ZeroPolicy for a smoke test."
        )
