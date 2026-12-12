"""The three plug-in boundaries. No simulator or model SDK is imported here."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

State = dict[str, Any]
ReplyT = TypeVar("ReplyT")
Reply_co = TypeVar("Reply_co", covariant=True)
Reply_contra = TypeVar("Reply_contra", contravariant=True)


class ContractError(ValueError):
    """An adapter returned data outside the declared interface."""


@dataclass(frozen=True)
class Tool:
    """One named capability. Parameters are a JSON Schema for Action.arguments."""

    name: str
    description: str
    parameters: State


@dataclass(frozen=True)
class Action:
    name: str
    arguments: State = field(default_factory=dict)


@dataclass(frozen=True)
class Observation:
    """State is JSON-serializable. Image is an optional JPEG captured at the same instant."""

    state: State
    image: bytes | None = None


@dataclass(frozen=True)
class Transition:
    """Evaluation signals stay outside the model's observation."""

    observation: Observation
    reward: float
    terminated: bool = False
    truncated: bool = False
    success: bool | None = None


@dataclass(frozen=True)
class Turn:
    task: str
    observation: Observation
    tools: tuple[Tool, ...]
    history: tuple[Action, ...]
    remaining: int


@dataclass(frozen=True)
class Request:
    turn: Turn
    max_actions: int = 1
    instruction: str = ""
    role: str = "model"


class Model(Protocol[Reply_co]):
    """The paired harness decides how to interpret this model's native reply."""

    def propose(self, request: Request) -> Reply_co: ...


class Harness(Protocol[Reply_contra]):
    """Select actions, optionally querying the model more than once."""

    def decide(self, turn: Turn, model: Model[Reply_contra]) -> Sequence[Action]: ...


class Environment(Protocol):
    @property
    def tools(self) -> tuple[Tool, ...]: ...

    def reset(self, *, seed: int) -> Observation: ...

    def step(self, action: Action) -> Transition: ...

    def close(self) -> None: ...
