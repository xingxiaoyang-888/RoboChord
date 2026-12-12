"""Let a planner select skills while a local controller emits Fetch controls."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

from robochord import Action, Agent, Request, Skill, SkillHarness, Stepwise, Tool, Turn
from robochord.envs import GymRobot
from robochord.models import ChatModel

DESCRIPTIONS = {
    "align": "Move the open gripper above the block. Repeat until horizontal error is below 0.009 m.",
    "lower": "Descend to the block with open fingers. Repeat until height error is below 0.007 m.",
    "grasp": "Close the gripper on the block and hold it.",
    "lift": "Raise the grasped block once before carrying it.",
    "carry": "Move the held block toward the goal, then lower it. Repeat until successful.",
}


def expand(turn: Turn, action: Action) -> list[Action]:
    state = turn.observation.state
    hand, block, goal = state["gripper_xyz"], state["block_xyz"], state["desired_goal"]
    if action.name in ("grasp", "lift"):
        values = [0.0, 0.0, 0.7 if action.name == "lift" else 0.0, -1.0]
        count = 3
    else:
        if action.name == "carry":
            source, target, grip = block, goal.copy(), -1.0
            if math.dist(block[:2], goal[:2]) > 0.028:
                target[2] = max(goal[2], block[2])
        else:
            source, target, grip = hand, block.copy(), 1.0
            if action.name == "align":
                target[2] += 0.085
        delta = [b - a for a, b in zip(source, target, strict=True)]
        count = max(1, math.ceil(max(map(abs, delta)) / 0.04))
        values = [x / (0.05 * count) for x in delta] + [grip]
    return [
        Action("control", {"values": values.copy()}) for _ in range(min(count, 4, turn.remaining))
    ]


def make_skills() -> list[Skill]:
    schema = {"type": "object", "properties": {}, "additionalProperties": False}
    return [
        Skill(Tool(name, description, schema), expand)
        for name, description in DESCRIPTIONS.items()
    ]


class PickPlanner:
    """Deterministic planner to test the same five tools without an API key."""

    def propose(self, request: Request) -> list[Action]:
        state = request.turn.observation.state
        hand, block = state["gripper_xyz"], state["block_xyz"]
        history = {skill.name for skill in request.turn.history}
        if "lift" in history:
            choice = "carry"
        elif "grasp" in history:
            choice = "lift"
        elif math.dist(hand[:2], block[:2]) > 0.009:
            choice = "align"
        elif abs(hand[2] - block[2]) > 0.007:
            choice = "lower"
        else:
            choice = "grasp"
        return [Action(choice)]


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
