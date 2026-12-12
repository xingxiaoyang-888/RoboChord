"""Expose a small vocabulary of skills to a planner without modifying the simulator."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Generic

from .contracts import Action, Harness, Model, ReplyT, Tool, Turn
from .validation import ActionSpace


@dataclass(frozen=True)
class Skill:
    tool: Tool
    expand: Callable[[Turn, Action], Sequence[Action]]


class SkillHarness(Generic[ReplyT]):
    """Delegate one skill choice, validate it, then compile it to native actions.

    The planner gets skill descriptions and previous skill selections. The skill
    implementation receives the original turn including executed primitive actions.
    Each expansion must respect the remaining primitive-step budget.
    """

    def __init__(self, planner: Harness[ReplyT], skills: Sequence[Skill]):
        self.planner = planner
        self.tools = deepcopy(tuple(s.tool for s in skills))
        self._space = ActionSpace(self.tools)
        self._skills = {s.tool.name: s for s in skills}
        self._history: list[Action] = []
        self.last_skill: Action | None = None

    @property
    def label(self) -> str:
        return f"SkillHarness({type(self.planner).__name__})"

    def decide(self, turn: Turn, model: Model[ReplyT]) -> Sequence[Action]:
        self.last_skill = None
        if not turn.history:
            self._history.clear()
        choice = self.planner.decide(
            deepcopy(replace(turn, tools=self.tools, history=tuple(self._history))), model
        )
        self._space.check(choice, 1)
        action = deepcopy(choice[0])
        self.last_skill = action
        plan = self._skills[action.name].expand(turn, deepcopy(action))
        self._history.append(action)
        return plan
