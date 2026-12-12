"""Five high-level tools for the Fetch pick task."""

import math

from .contracts import Action, Request, Tool, Turn
from .skills import Skill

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
