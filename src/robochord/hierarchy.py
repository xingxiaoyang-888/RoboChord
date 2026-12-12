"""Route a single budgeted model interface across a planner, executor and optional critic."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, replace

from .contracts import Action, ContractError, Model, Request, Tool, Turn
from .validation import ActionSpace, positive

Proposer = Model[Sequence[Action]]

_DELEGATE = Tool(
    "delegate",
    "Give the executor one short, concrete subtask using the current observation.",
    {
        "type": "object",
        "properties": {"instruction": {"type": "string", "pattern": r"\S", "maxLength": 1024}},
        "required": ["instruction"],
        "additionalProperties": False,
    },
)
_EMPTY = {"type": "object", "properties": {}, "additionalProperties": False}
_REVIEW = (
    Tool("approve", "Execute the entire candidate sequence.", _EMPTY),
    Tool("reject", "Discard the candidate without executing it.", _EMPTY),
)


@dataclass(frozen=True)
class Team:
    """Use as Agent.model with Hierarchical. Each role proposes structured actions."""

    planner: Proposer
    executor: Proposer
    verifier: Proposer | None = None

    @property
    def label(self) -> str:
        members = []
        for role, member in (
            ("planner", self.planner),
            ("executor", self.executor),
            ("verifier", self.verifier),
        ):
            if member is not None:
                name = getattr(member, "label", None)
                members.append(
                    f"{role}={name if isinstance(name, str) else type(member).__name__}"
                )
        return ", ".join(members)

    def propose(self, request: Request) -> Sequence[Action]:
        model = {
            "planner": self.planner,
            "executor": self.executor,
            "verifier": self.verifier,
        }.get(request.role)
        if model is None:
            raise ContractError("Missing model for requested role")
        return model.propose(request)


class Hierarchical:
    """Plan one subtask, generate a native chunk, optionally review before executing."""

    def __init__(self, size: int = 1, *, verify: bool = False, retries: int = 0):
        positive(size, "size")
        positive(retries, "retries", allow_zero=True)
        if not verify and retries:
            raise ValueError("Retries require a verifier")
        self.size, self.verify, self.retries = size, verify, retries
        self.last_skill: Action | None = None
        self._delegate = ActionSpace((_DELEGATE,))
        self._review = ActionSpace(_REVIEW)
        self._history: list[Action] = []

    @property
    def label(self) -> str:
        return f"Hierarchical({self.size}, verify={self.verify}, retries={self.retries})"

    def decide(self, turn: Turn, model: Proposer) -> Sequence[Action]:
        self.last_skill = None
        if not turn.history:
            self._history.clear()
        planning = replace(turn, tools=(_DELEGATE,), history=tuple(self._history))
        native = ActionSpace(turn.tools)
        limit = min(turn.remaining, self.size)
        feedback = ""
        for _ in range(self.retries + 1):
            proposal = model.propose(
                Request(deepcopy(planning), instruction=feedback, role="planner")
            )
            self._delegate.check(proposal, 1)
            self.last_skill = deepcopy(proposal[0])
            subtask = self.last_skill.arguments["instruction"]
            execution = replace(turn, task=subtask)
            actions = deepcopy(model.propose(Request(deepcopy(execution), limit, role="executor")))
            native.check(actions, limit)
            if self.verify:
                candidate = {"subtask": subtask, "actions": [asdict(a) for a in actions]}
                review = replace(
                    turn,
                    tools=_REVIEW,
                    observation=replace(
                        turn.observation,
                        state={"current": turn.observation.state, "candidate": candidate},
                    ),
                )
                result = model.propose(
                    Request(
                        deepcopy(review),
                        instruction="Review this candidate for the original task.",
                        role="verifier",
                    )
                )
                self._review.check(result, 1)
                if result[0].name == "reject":
                    feedback = (
                        "The verifier rejected the last candidate. Choose a revised subtask."
                    )
                    planning = replace(
                        planning,
                        observation=replace(
                            turn.observation,
                            state={"current": turn.observation.state, "rejected": candidate},
                        ),
                    )
                    continue
            self._history.append(self.last_skill)
            return actions
        raise ContractError(
            "Verifier rejected all candidates. No action executed for this decision."
        )
