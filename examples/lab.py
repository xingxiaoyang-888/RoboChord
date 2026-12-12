"""A user-space simulator, motor adapter, decision graph and evaluation metric.

Run as a standalone Python script after installing RoboChord. All models are
deterministic functions. No network, checkpoint or physics package is needed.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from robochord import (
    Action,
    Episode,
    GraphContext,
    Observation,
    Request,
    Tool,
    Transition,
    load_workflow,
    run_workflow,
)

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "lab.yaml"


def movement(name: str, unit: str) -> Tool:
    return Tool(
        name,
        unit,
        {
            "type": "object",
            "properties": {"delta": {"type": "integer", "minimum": -2, "maximum": 2}},
            "required": ["delta"],
            "additionalProperties": False,
        },
    )


class Rail:
    """A discrete carriage with a reverse-mounted encoder and a one-frame marker."""

    tools = (movement("drive", "Relative encoder ticks"),)

    def reset(self, *, seed: int) -> Observation:
        self.encoder = 0
        self.target = -(6 + seed % 2)
        return Observation({"encoder": 0, "beacon": self.target})

    def step(self, action: Action) -> Transition:
        self.encoder += action.arguments["delta"]
        reached = self.encoder == self.target
        state = {"encoder": self.encoder, "beacon": None}
        return Transition(Observation(state), float(reached), terminated=reached, success=reached)

    def close(self) -> None:
        pass


class ReverseMotor:
    """Keep the encoder convention out of the policy and the decision graph."""

    def tools(self, native: tuple[Tool, ...]) -> tuple[Tool, ...]:
        return (movement("advance", "Relative distance along the rail"),)

    def observe(self, native: Observation) -> Observation:
        beacon = native.state["beacon"]
        return Observation(
            {
                "position": -native.state["encoder"],
                "marker": -beacon if beacon is not None else None,
            }
        )

    def act(self, action: Action, native: Observation) -> Action:
        return Action("drive", {"delta": -action.arguments["delta"]})


class Stride:
    def __init__(self, distance: int):
        self.distance = distance

    def propose(self, request: Request) -> Action:
        # A node can consume a single Action or a model-specific Python type.
        return Action("advance", {"delta": self.distance})


class Predict:
    """An exact one-step transition model for the toy rail."""

    def propose(self, request: Request) -> list[int]:
        state = request.turn.observation.state
        return [state["position"] + delta for delta in state["candidates"]]


def remember(ctx: GraphContext) -> str:
    ctx.memory["target"] = ctx.turn.observation.state["marker"]
    return "stride"


def select(ctx: GraphContext) -> list[Action]:
    candidates = [ctx.scratch["long"], ctx.scratch["short"]]
    state = dict(ctx.turn.observation.state)
    state["candidates"] = [a.arguments["delta"] for a in candidates]
    turn = replace(ctx.turn, observation=Observation(state))
    estimates = ctx.ask("dynamics", Request(turn))
    target = ctx.memory["target"]
    best = min(range(len(candidates)), key=lambda i: abs(estimates[i] - target))
    return [candidates[best]]


class OneAtATime:
    """A second, graph-free harness. Reuse the same model registry and task."""

    def decide(self, turn, model):
        return [model.propose(Request(turn, role="slow"))]


def motor_travel(episode: Episode) -> int:
    return sum(
        abs(step.native_action.arguments["delta"])
        for step in episode.steps
        if step.native_action is not None
    )


def experiment(output: Path, config_path: Path = CONFIG) -> None:
    config = load_workflow(config_path)
    factories = {
        "rail": Rail,
        "motor": ReverseMotor,
        "stride": lambda: Stride(2),
        "creep": lambda: Stride(1),
        "predict": Predict,
        "remember": lambda: remember,
        "select": lambda: select,
        "single": OneAtATime,
    }
    for case in ("lookahead", "single"):
        if case == "single":
            config["harness"] = {"type": "local", "name": "single"}
        rows = run_workflow(
            config,
            output=output / case,
            factories=factories,
            metrics={"motor_travel": motor_travel},
        )
        for row in rows:
            print(case, row["seed"], row["steps"], "steps", row["metrics"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/lab"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    experiment(args.out, args.config)
