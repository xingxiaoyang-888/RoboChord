"""System 0 controllers and an offline System 1 policy for Cartesian reaching."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from .contracts import Action, ContractError, Request, State, Tool, Turn


class Controller(Protocol):
    """Translate a System 1 target into one native action using the latest observation."""

    def targets(self, tools: tuple[Tool, ...]) -> tuple[Tool, ...]:
        """Describe the target space to System 1 given the environment's native tools."""
        ...

    def reset(self) -> None:
        """Clear controller state at the start of each episode."""
        ...

    def control(self, turn: Turn, target: Action, *, fresh: bool) -> Action:
        """A fresh target has just arrived. Otherwise track the previously issued target."""
        ...


class NativeControl:
    """Forward each native action once. Repeating a delta could compound the displacement."""

    def targets(self, tools: tuple[Tool, ...]) -> tuple[Tool, ...]:
        return tools

    def reset(self) -> None:
        pass

    def control(self, turn: Turn, target: Action, *, fresh: bool) -> Action:
        if not fresh:
            raise ContractError("NativeControl needs a fresh action on every control tick")
        return target


def _finite(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _xyz(value: object, name: str) -> list[float]:
    if not isinstance(value, list) or len(value) != 3 or not all(map(_finite, value)):
        raise ContractError(f"{name} must contain three finite coordinates in meters")
    return [float(x) for x in value]


def _vector_schema(name: str, size: int, **bounds: float) -> State:
    vector = {
        "type": "array",
        "minItems": size,
        "maxItems": size,
        "items": {"type": "number", **bounds},
    }
    return {
        "type": "object",
        "properties": {name: vector},
        "required": [name],
        "additionalProperties": False,
    }


@dataclass(frozen=True)
class ReachControl:
    """Track an absolute XYZ target with proportional feedback on every simulator step."""

    gain: float = 0.8

    def __post_init__(self) -> None:
        if not _finite(self.gain) or self.gain <= 0:
            raise ValueError("gain must be positive and finite")

    @property
    def label(self) -> str:
        return f"ReachControl(gain={self.gain})"

    def targets(self, tools: tuple[Tool, ...]) -> tuple[Tool, ...]:
        native = _vector_schema("values", 4, minimum=-1, maximum=1)
        if len(tools) != 1 or tools[0].name != "control" or tools[0].parameters != native:
            raise ContractError("ReachControl needs a normalized four-dimensional control tool")
        return (
            Tool(
                "reach",
                "Set the absolute gripper target [x, y, z] in world coordinates (meters).",
                _vector_schema("xyz", 3),
            ),
        )

    def reset(self) -> None:
        pass

    def control(self, turn: Turn, target: Action, *, fresh: bool) -> Action:
        state = turn.observation.state
        if state.get("environment") not in ("FetchReach-v4", "PandaReach-v0"):
            raise ContractError("ReachControl supports FetchReach-v4 and PandaReach-v0")
        if target.name != "reach" or target.arguments.keys() != {"xyz"}:
            raise ContractError("ReachControl expects a reach target with xyz coordinates")
        goal = _xyz(target.arguments["xyz"], "xyz")
        hand = _xyz(state.get("gripper_xyz"), "gripper_xyz")
        # Both environments map one unit of normalized displacement to 5 cm per axis.
        values = [
            max(-1.0, min(1.0, self.gain * (g - h) / 0.05))
            for g, h in zip(goal, hand, strict=True)
        ]
        return Action("control", {"values": [*values, 0.0]})


class ReachPolicy:
    """Issue the observed desired_goal for a reaching subtask without language inference."""

    def propose(self, request: Request) -> list[Action]:
        turn = request.turn
        if not any(tool.name == "reach" for tool in turn.tools):
            raise ContractError("ReachPolicy requires a reach target tool")
        goal = _xyz(turn.observation.state.get("desired_goal"), "desired_goal")
        return [Action("reach", {"xyz": goal})]
