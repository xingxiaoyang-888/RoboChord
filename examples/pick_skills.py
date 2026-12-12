"""Let a planner select skills while a local controller emits Fetch controls."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from robochord import Agent, SkillHarness, Stepwise
from robochord.envs import GymRobot
from robochord.models import ChatModel
from robochord.pick import PickPlanner, make_skills


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--base-url")
    parser.add_argument("--chat-model")
    parser.add_argument("--rgb", action="store_true")
    parser.add_argument("--report", type=Path, default=Path("runs/skills.html"))
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    if bool(args.base_url) != bool(args.chat_model):
        parser.error("Specify both --base-url and --chat-model for a chat planner.")
    if args.trace and args.trace.resolve() == args.report.resolve():
        parser.error("Choose different files for trace and report.")
    planner = (
        ChatModel(
            args.chat_model, base_url=args.base_url, api_key=os.environ.get("ROBOCHORD_API_KEY")
        )
        if args.chat_model
        else PickPlanner()
    )
    robot = GymRobot("pick", rgb=args.rgb)
    harness = SkillHarness(Stepwise(), make_skills())
    with Agent(planner, harness, robot) as agent:
        try:
            ep = agent.run(robot.task, seed=args.seed, max_calls=20, max_steps=50)
        finally:
            if agent.last_episode is not None:
                agent.last_episode.report(args.report)
                if args.trace:
                    agent.last_episode.save(args.trace, images=args.rgb)
    print(" -> ".join(d.skill.name for d in ep.decisions if d.skill))
    print(ep.summary())


if __name__ == "__main__":
    main()
