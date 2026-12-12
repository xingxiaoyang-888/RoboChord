"""Let a local vision model choose the first Fetch skill from a live MuJoCo image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from robochord import Agent, SkillHarness, Stepwise
from robochord.envs import GymRobot
from robochord.models.vision import VisionPlanner
from robochord.pick import make_skills


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--report", type=Path, default=Path("runs/vision.html"))
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    if args.trace and args.trace.resolve() == args.report.resolve():
        parser.error("Choose different trace and report paths")
    try:
        import torch

        torch.set_num_threads(min(3, torch.get_num_threads()))
        planner = VisionPlanner.from_local(args.model_dir, device=args.device)
    except ImportError:
        parser.error("Install the vision dependencies described in docs/vision.md")

    skills = [s for s in make_skills() if s.tool.name in ("align", "lower", "grasp")]
    robot = GymRobot("pick", rgb=True)
    with Agent(planner, SkillHarness(Stepwise(), skills), robot) as agent:
        episode = agent.run(robot.task, seed=args.seed, max_calls=1, max_steps=4)
    episode.report(args.report)
    if args.trace:
        episode.save(args.trace, images=True)
    selected = episode.decisions[0].skill
    if selected is None or not episode.steps:
        raise RuntimeError("No skill executed")
    print(
        json.dumps(
            {"logits": planner.last_scores, "selected": selected.name, **episode.summary()},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
