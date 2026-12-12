"""Validation shared by native controls and higher-level skill calls."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from .contracts import Action, ContractError, Observation, Tool, Transition


def positive(value: int, name: str, *, allow_zero: bool = False) -> None:
    minimum = 0 if allow_zero else 1
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def finite_json(value: Any) -> None:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ContractError("Expected finite JSON data") from exc


def observation(obs: Observation) -> Observation:
    if not isinstance(obs, Observation) or not isinstance(obs.state, dict):
        raise ContractError("Expected Observation with a state dictionary")
    if obs.image is not None and not isinstance(obs.image, bytes):
        raise ContractError("Observation.image must contain JPEG bytes")
    finite_json(obs.state)
    return obs


def check_result(result: Transition) -> None:
    if not isinstance(result, Transition):
        raise ContractError("step() must return a Transition")
    observation(result.observation)
    if not (
        type(result.terminated) is bool
        and type(result.truncated) is bool
        and (result.success is None or type(result.success) is bool)
    ):
        raise ContractError("Use Python booleans for terminal flags and bool or None for success")
    if (
        isinstance(result.reward, bool)
        or not isinstance(result.reward, (int, float))
        or not math.isfinite(result.reward)
    ):
        raise ContractError("Expected a finite reward")


class ActionSpace:
    """Validate the whole sequence before the first step. Never echo model arguments."""

    def __init__(self, tools: Sequence[Tool]) -> None:
        self.validators: dict[str, Draft202012Validator] = {}
        for tool in tools:
            if (
                not isinstance(tool, Tool)
                or not isinstance(tool.name, str)
                or not tool.name.strip()
                or tool.name in self.validators
            ):
                raise ContractError("Tool names must be non-empty and unique")
            if not isinstance(tool.parameters, dict) or not isinstance(tool.description, str):
                raise ContractError("Expected a tool description and parameter schema")
            finite_json(tool.parameters)
            try:
                Draft202012Validator.check_schema(tool.parameters)
            except SchemaError as exc:
                raise ContractError(f"Invalid schema for tool {tool.name}") from exc
            self.validators[tool.name] = Draft202012Validator(tool.parameters)
        if not self.validators:
            raise ContractError("Expected at least one tool")

    def check(self, actions: Sequence[Action], limit: int) -> None:
        if not isinstance(actions, Sequence) or isinstance(actions, (str, bytes)):
            raise ContractError("Expected a sequence of actions")
        if not 1 <= len(actions) <= limit:
            raise ContractError(f"Expected 1..{limit} actions, received {len(actions)}")
        for idx, action in enumerate(actions):
            if not isinstance(action, Action) or not isinstance(action.arguments, dict):
                raise ContractError("Expected Action objects with dictionary arguments")
            if not isinstance(action.name, str) or action.name not in self.validators:
                raise ContractError(
                    f"Unknown tool in action {idx + 1}. Available: {', '.join(self.validators)}"
                )
            finite_json(action.arguments)
            error = next(self.validators[action.name].iter_errors(action.arguments), None)
            if error:
                raise ContractError(
                    f"Action {idx + 1} ({action.name}) violates the {error.validator} constraint"
                )
