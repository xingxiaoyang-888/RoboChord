"""Tiny symbolic sorting task. Useful for testing tool use without a physics install."""

from __future__ import annotations

from random import Random

from ..contracts import Action, Observation, Tool, Transition

COLORS = ("coral", "indigo", "mint")


def _tool(name: str, arg: str, description: str) -> Tool:
    return Tool(
        name,
        description,
        {
            "type": "object",
            "properties": {arg: {"type": "string", "enum": list(COLORS)}},
            "required": [arg],
            "additionalProperties": False,
        },
    )


class Tabletop:
    label = "tabletop"
    task = "Sort all three blocks into bins matching their colors."
    tools = (
        _tool("pick", "block", "Pick a block from the table with an empty gripper."),
        _tool("place", "bin", "Release the held block into the bin of the same color."),
    )

    def reset(self, *, seed: int) -> Observation:
        self.blocks = list(COLORS)
        Random(seed).shuffle(self.blocks)
        self.held: str | None = None
        self.sorted: list[str] = []
        return self._observe("ready")

    def _observe(self, feedback: str) -> Observation:
        return Observation(
            {
                "blocks": self.blocks.copy(),
                "held": self.held,
                "sorted": self.sorted.copy(),
                "feedback": feedback,
            }
        )

    def step(self, action: Action) -> Transition:
        reward = -0.1
        feedback = "Action failed. Check the held block and the target bin."
        if action.name == "pick" and self.held is None:
            color = action.arguments["block"]
            if color in self.blocks:
                self.held = color
                self.blocks.remove(color)
                reward, feedback = 0.0, f"Picked {color}"
        elif action.name == "place" and self.held is not None:
            if action.arguments["bin"] == self.held:
                self.sorted.append(self.held)
                reward, feedback = 1.0, f"Sorted {self.held}"
                self.held = None
        done = len(self.sorted) == len(COLORS)
        return Transition(self._observe(feedback), reward, terminated=done, success=done)

    def close(self) -> None:
        pass
