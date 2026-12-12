"""Compare two interruption rules with exactly the same models, task and seed."""

from __future__ import annotations

import argparse
from pathlib import Path

from robochord import Action, Agent, Request, System210, SystemModels, Tool, Turn
from robochord.envs import Tabletop


class Priority:
    """S2 changes the priority once the first block has reached a bin."""

    def propose(self, request: Request) -> list[Action]:
        done = request.turn.observation.state["sorted"]
        goal = "Last color first" if done else "First color first"
        return [Action("delegate", {"instruction": goal})]


class Order:
    """S1 orders the remaining colors according to the latest subgoal."""

    def propose(self, request: Request) -> list[Action]:
        blocks = request.turn.observation.state["blocks"]
        order = sorted(blocks, reverse=request.turn.task == "Last color first")
        return [Action("sort", {"block": color}) for color in order[: request.max_actions]]


class SortControl:
    """S0 tracks one color for two ticks using the current gripper state."""

    def targets(self, tools: tuple[Tool, ...]) -> tuple[Tool, ...]:
        pick = next(tool for tool in tools if tool.name == "pick")
        return (Tool("sort", "Sort a block into its matching bin.", pick.parameters),)

    def reset(self) -> None:
        pass

    def control(self, turn: Turn, target: Action, *, fresh: bool) -> Action:
        held = turn.observation.state["held"]
        if held is not None:
            return Action("place", {"bin": held})
        return Action("pick", {"block": target.arguments["block"]})


def main(output: Path) -> None:
    for interruptible in (True, False):
        name = "interrupt" if interruptible else "drain"
        loop = System210(
            controller=SortControl(),
            planner_hz=2,
            policy_hz=2,
            control_hz=4,
            chunk=3,
            interruptible=interruptible,
        )
        models = SystemModels(policy=Order(), planner=Priority())
        with Agent(models, loop, Tabletop()) as agent:
            episode = agent.run(Tabletop.task, seed=7, max_steps=6)
        episode.save(output / f"{name}.json")
        episode.report(output / f"{name}.html")
        print(name, episode.steps[-1].observation.state["sorted"])
        for decision in episode.decisions:
            tick = decision.system
            if tick:
                print(f"  tick {tick.tick}  {tick.goal:18}  {', '.join(tick.events)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/priority"))
    main(parser.parse_args().out)
