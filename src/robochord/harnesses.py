"""Reference harnesses for structured proposals and raw language-model replies."""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from .contracts import Action, ContractError, Model, Request, Turn


def _propose(turn: Turn, model: Model[Sequence[Action]], limit: int) -> Sequence[Action]:
    plan = model.propose(Request(turn, max_actions=limit))
    if (
        not isinstance(plan, Sequence)
        or isinstance(plan, (str, bytes))
        or not 1 <= len(plan) <= limit
    ):
        raise ContractError(f"Expected 1..{limit} actions from the model")
    return plan


@dataclass(frozen=True)
class Stepwise:
    """Request a new decision after every observation."""

    def decide(self, turn: Turn, model: Model[Sequence[Action]]) -> Sequence[Action]:
        return _propose(turn, model, 1)


@dataclass(frozen=True)
class Chunked:
    """Commit to a bounded plan, stopping early if the environment ends."""

    size: int = 4

    def __post_init__(self) -> None:
        if isinstance(self.size, bool) or not isinstance(self.size, int) or self.size < 1:
            raise ValueError("Chunk size must be a positive integer")

    @property
    def label(self) -> str:
        return f"Chunked({self.size})"

    def decide(self, turn: Turn, model: Model[Sequence[Action]]) -> Sequence[Action]:
        return _propose(turn, model, min(turn.remaining, self.size))


class JsonHarness:
    """Teach a text-only model the tool schema, then parse a single JSON action."""

    def decide(self, turn: Turn, model: Model[str]) -> Sequence[Action]:
        tools = json.dumps([asdict(tool) for tool in turn.tools], ensure_ascii=False)
        instruction = (
            'Choose one action. Return only a JSON object {"name": "...", "arguments": {...}}. '
            "Available simulator tools: " + tools
        )
        reply = model.propose(Request(turn, instruction=instruction))
        try:
            item = json.loads(reply)
            if not isinstance(item, dict) or set(item) != {"name", "arguments"}:
                raise ValueError("Unexpected action keys")
            return [Action(item["name"], item["arguments"])]
        except (TypeError, ValueError) as exc:
            raise ContractError("Expected one JSON action with name and arguments") from exc
