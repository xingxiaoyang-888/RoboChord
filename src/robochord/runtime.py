"""Validate each proposed plan before its first side effect and enforce the step budget."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Generic

from jsonschema import Draft202012Validator

from .contracts import (
    Action,
    ContractError,
    Environment,
    Harness,
    Model,
    Observation,
    ReplyT,
    Request,
    Turn,
)
from .episode import Decision, Episode, Step


def _check_json(value: object) -> None:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ContractError("Expected finite JSON data") from exc


def _observation(obs: Observation) -> Observation:
    if not isinstance(obs, Observation) or not isinstance(obs.state, dict):
        raise ContractError("Expected Observation with a state dictionary")
    if obs.image is not None and not isinstance(obs.image, bytes):
        raise ContractError("Observation.image must contain JPEG bytes")
    _check_json(obs.state)
    return obs


def _check_length(actions: Sequence[Action], limit: int) -> None:
    if not isinstance(actions, Sequence) or isinstance(actions, (str, bytes)):
        raise ContractError("Expected a sequence of actions")
    if not 1 <= len(actions) <= limit:
        raise ContractError(f"Expected 1..{limit} actions, received {len(actions)}")


@dataclass
class _MeteredModel(Generic[ReplyT]):
    inner: Model[ReplyT]
    calls: int = 0

    def propose(self, request: Request) -> ReplyT:
        self.calls += 1
        return self.inner.propose(request)


def _label(component: object) -> str:
    # Never stringify a model/client, which could include a token or request headers.
    return getattr(component, "label", None) or type(component).__name__


@dataclass
class Agent(Generic[ReplyT]):
    model: Model[ReplyT]
    harness: Harness[ReplyT]
    env: Environment

    def __enter__(self) -> Agent[ReplyT]:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        self.env.close()

    def run(self, task: str, *, seed: int = 0, max_steps: int = 50) -> Episode:
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        if not task.strip():
            raise ValueError("task must not be empty")

        initial = obs = _observation(self.env.reset(seed=seed))
        tools = tuple(self.env.tools)
        validators: dict[str, Draft202012Validator] = {}
        for tool in tools:
            if not tool.name or tool.name in validators:
                raise ContractError("Tool names must be non-empty and unique")
            Draft202012Validator.check_schema(tool.parameters)
            validators[tool.name] = Draft202012Validator(tool.parameters)
        if not validators:
            raise ContractError("The environment did not expose any tools")

        steps: list[Step] = []
        decisions: list[Decision] = []
        stop = "budget"
        while len(steps) < max_steps:
            remaining = max_steps - len(steps)
            turn = Turn(task, obs, tools, tuple(s.action for s in steps), remaining)
            metered = _MeteredModel(self.model)
            start = perf_counter()
            plan = self.harness.decide(turn, metered)
            elapsed = (perf_counter() - start) * 1000
            _check_length(plan, remaining)
            for action in plan:
                if not isinstance(action, Action) or not isinstance(action.arguments, dict):
                    raise ContractError("Expected Action objects with dictionary arguments")
                if not isinstance(action.name, str) or action.name not in validators:
                    raise ContractError(f"Unknown tool {action.name!r}")
                _check_json(action.arguments)
                error = next(validators[action.name].iter_errors(action.arguments), None)
                if error:
                    raise ContractError(f"{action.name} at {error.json_path}: {error.message}")

            index = len(decisions)
            decisions.append(Decision(metered.calls, len(plan), elapsed))
            for item in plan:
                start = perf_counter()
                result = self.env.step(item)
                env_ms = (perf_counter() - start) * 1000
                obs = _observation(result.observation)
                reward = float(result.reward)
                if not math.isfinite(reward):
                    raise ContractError("Non-finite reward")
                steps.append(
                    Step(
                        index,
                        item,
                        obs,
                        reward,
                        result.terminated,
                        result.truncated,
                        result.success,
                        env_ms,
                    )
                )
                if result.success is True or result.terminated or result.truncated:
                    stop = (
                        "success"
                        if result.success is True
                        else "terminated"
                        if result.terminated
                        else "truncated"
                    )
                    break
            if stop != "budget":
                break

        return Episode(
            task,
            seed,
            max_steps,
            _label(self.model),
            _label(self.harness),
            _label(self.env),
            initial,
            tuple(decisions),
            tuple(steps),
            stop,
        )
