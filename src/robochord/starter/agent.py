"""Edit the model, node or metric here. Edit their connections in workflow.yaml."""

from __future__ import annotations

import argparse
from pathlib import Path

from robochord import Action, Episode, GraphContext, Request, load_workflow, run_workflow


class ChooseColor:
    def propose(self, request: Request) -> str:
        # Replace this rule with your own model. Its native reply is a string.
        return min(request.turn.observation.state["blocks"])


def pick(ctx: GraphContext) -> list[Action]:
    # Scratch is shared within this decision. Memory persists through the episode.
    color = ctx.scratch["color"]
    ctx.memory.setdefault("order", []).append(color)
    return [Action("pick", {"block": color})]


def holding_steps(episode: Episode) -> int:
    return sum(step.observation.state["held"] is not None for step in episode.steps)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/first"))
    args = parser.parse_args()
    config = load_workflow(Path(__file__).with_name("workflow.yaml"))
    rows = run_workflow(
        config,
        factories={"choose_color": ChooseColor, "pick": lambda: pick},
        metrics={"holding_steps": holding_steps},
        output=args.out,
    )
    for row in rows:
        print(row["metrics"])
        print(args.out / f"seed-{row['seed']}.html")


if __name__ == "__main__":
    main()
