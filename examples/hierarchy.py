"""Run three local roles with a shared budget. The verifier checks block and bin identity."""

from __future__ import annotations

import argparse
from pathlib import Path

from robochord import Action, Request, load_workflow, run_workflow


class Planner:
    def propose(self, request: Request) -> list[Action]:
        state = request.turn.observation.state
        block = state.get("current", state)["blocks"][0]
        return [Action("delegate", {"instruction": block})]


class Sorter:
    def propose(self, request: Request) -> list[Action]:
        color = request.turn.task
        return [Action("pick", {"block": color}), Action("place", {"bin": color})]


class Checker:
    def propose(self, request: Request) -> list[Action]:
        state = request.turn.observation.state
        plan = state["candidate"]
        color = plan["subtask"]
        expected = [
            {"name": "pick", "arguments": {"block": color}},
            {"name": "place", "arguments": {"bin": color}},
        ]
        ok = color in state["current"]["blocks"] and plan["actions"] == expected
        return [Action("approve" if ok else "reject")]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    config = load_workflow(Path(__file__).resolve().parents[1] / "configs/hierarchy.yaml")
    result = run_workflow(
        config,
        factories={"planner": Planner, "sorter": Sorter, "checker": Checker},
        output=args.out,
    )
    print(result)
    if not result[0]["success"]:
        raise SystemExit("Sort did not finish")
