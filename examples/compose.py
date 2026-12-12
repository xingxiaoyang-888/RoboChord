"""Build a feedback loop from two offline policies, memory and a bounded retry."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from robochord import Action, Agent, GraphContext, GraphHarness, ModelRouter, Observation, Request
from robochord.envs import Tabletop


class EdgePolicy:
    def __init__(self, index: int):
        self.index = index

    def propose(self, request: Request) -> str:
        return request.turn.observation.state["choices"][self.index]


def compose(reverse: bool) -> GraphHarness:
    def memory(ctx: GraphContext) -> str:
        state = ctx.turn.observation.state
        if "order" not in ctx.memory:
            ctx.memory["order"] = sorted(state["blocks"], reverse=reverse)
        if state["held"] is not None:
            return "controller"
        ctx.scratch["choices"] = state["blocks"].copy()
        return "planner"

    def planner(ctx: GraphContext) -> str:
        done = len(ctx.turn.observation.state["sorted"])
        ctx.scratch["target"] = ctx.memory["order"][done]
        choices = ctx.scratch["choices"]
        if len(choices) == 1:
            ctx.scratch["proposals"] = choices
            return "select"
        # Both policies see the same choices. The graph calls them in sequence.
        turn = replace(ctx.turn, observation=Observation({"choices": choices}))
        ctx.scratch["request"] = Request(turn)
        return "policy_a"

    def policy_a(ctx: GraphContext) -> str:
        ctx.scratch["proposals"] = [ctx.ask("first", ctx.scratch["request"])]
        return "policy_b"

    def policy_b(ctx: GraphContext) -> str:
        ctx.scratch["proposals"].append(ctx.ask("last", ctx.scratch["request"]))
        return "select"

    def select(ctx: GraphContext) -> str:
        proposals = ctx.scratch["proposals"]
        if ctx.scratch["target"] in proposals:
            return "controller"
        choices = ctx.scratch["choices"]
        ctx.scratch["choices"] = [c for c in choices if c not in proposals]
        return "planner"

    def controller(ctx: GraphContext) -> list[Action]:
        held = ctx.turn.observation.state["held"]
        if held is not None:
            return [Action("place", {"bin": held})]
        return [Action("pick", {"block": ctx.scratch["target"]})]

    nodes = (memory, planner, policy_a, policy_b, select, controller)
    return GraphHarness({node.__name__: node for node in nodes}, start="memory", max_hops=8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/compose"))
    parser.add_argument("--reverse", action="store_true", help="Reverse the target order.")
    args = parser.parse_args()
    models = ModelRouter({"first": EdgePolicy(0), "last": EdgePolicy(-1)})
    with Agent(models, compose(args.reverse), Tabletop()) as agent:
        episode = agent.run(Tabletop.task, seed=7, max_steps=6, max_calls=4)
    episode.save(args.out / "seed-7.json")
    episode.report(args.out / "seed-7.html")
    for i, decision in enumerate(episode.decisions, 1):
        print(f"D{i}", " -> ".join(decision.path))
    if not episode.success:
        raise SystemExit(episode.error or episode.stop)
    print("Sorted", episode.steps[-1].observation.state["sorted"])
    print(len(episode.steps), "steps,", episode.model_calls, "policy calls")
