"""Version 1 trace reader. Only plain JSON data is reconstructed."""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path

from .contracts import Action, ContractError, Observation, State, Transition
from .episode import Decision, Episode, Step, SystemTick
from .evaluation import validate_scores
from .graph import validate_name
from .validation import check_result, finite_json, observation, positive

_ROLES = ("model", "planner", "executor", "verifier", "system2", "system1", "system0")


def _obs(raw: State) -> Observation:
    image = base64.b64decode(raw["jpeg"], validate=True) if "jpeg" in raw else None
    return observation(Observation(raw["state"], image))


def _time(value: float) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("invalid elapsed time")
    return value


def _action(item: State) -> Action:
    action = Action(**item)
    if (
        not isinstance(action.name, str)
        or not action.name
        or not isinstance(action.arguments, dict)
    ):
        raise ValueError("invalid action")
    return action


def _system(item: State) -> SystemTick:
    positive(item["tick"], "tick", allow_zero=True)
    positive(item["frequency"], "frequency")
    positive(item["buffered"], "buffered", allow_zero=True)
    events = item["events"]
    if (
        not isinstance(item["goal"], str)
        or type(item["fresh"]) is not bool
        or not isinstance(events, list)
        or any(not isinstance(event, str) or not event.strip() for event in events)
    ):
        raise ValueError("invalid system tick")
    target = _action(item["target"]) if item["target"] is not None else None
    return SystemTick(
        item["tick"],
        item["frequency"],
        item["goal"],
        target,
        item["fresh"],
        item["buffered"],
        tuple(events),
    )


def _names(data: State, key: str) -> tuple[str, ...]:
    items = data.get(key, [])
    if not isinstance(items, list):
        raise ValueError("invalid graph trace")
    for item in items:
        validate_name(item)
    return tuple(items)


def _read(raw: State) -> Episode:
    if (
        not isinstance(raw, dict)
        or type(raw.get("schema_version")) is not int
        or raw.get("schema_version") != 1
    ):
        raise ContractError("Unsupported trace format. Expected RoboChord schema_version 1")
    summary = raw["summary"]
    for field in ("model", "task", "harness", "environment"):
        if not isinstance(summary[field], str) or not summary[field].strip():
            raise ValueError("invalid summary")
    positive(summary["seed"], "seed", allow_zero=True)
    positive(summary["max_steps"], "max_steps")
    limit = summary.get("max_calls")
    if limit is not None:
        positive(limit, "max_calls", allow_zero=True)
    if "metrics" in summary:
        validate_scores(summary["metrics"])
    decisions = []
    for d in raw["decisions"]:
        positive(d["model_calls"], "calls", allow_zero=True)
        positive(d["proposed"], "proposed", allow_zero=True)
        skill = _action(d["skill"]) if d.get("skill") is not None else None
        system = _system(d["system"]) if d.get("system") is not None else None
        roles = d.get("roles", [])
        if (
            not isinstance(roles, list)
            or (roles and len(roles) != d["model_calls"])
            or any(role not in _ROLES for role in roles)
        ):
            raise ValueError("invalid model roles")
        path, calls = _names(d, "path"), _names(d, "calls")
        if (calls and len(calls) != d["model_calls"]) or (path and system is not None):
            raise ValueError("inconsistent graph trace")
        decisions.append(
            Decision(
                d["model_calls"],
                d["proposed"],
                _time(d["elapsed_ms"]),
                skill,
                tuple(roles),
                system,
                path,
                calls,
            )
        )
    steps: list[Step] = []
    counts = [0] * len(decisions)
    end = None
    for entry in raw["steps"]:
        idx = entry["decision"]
        positive(idx, "decision", allow_zero=True)
        if idx >= len(decisions) or end or (steps and idx < steps[-1].decision):
            raise ValueError("invalid step ordering")
        counts[idx] += 1
        action = _action(entry["action"])
        result = Transition(
            _obs(entry["observation"]),
            entry["reward"],
            entry["terminated"],
            entry["truncated"],
            entry["success"],
        )
        check_result(result)
        steps.append(
            Step(
                idx,
                action,
                result.observation,
                result.reward,
                result.terminated,
                result.truncated,
                result.success,
                _time(entry["env_ms"]),
                _action(entry["native_action"])
                if entry.get("native_action") is not None
                else None,
            )
        )
        if result.success:
            end = "success"
        elif result.terminated or result.truncated:
            end = "terminated" if result.terminated else "truncated"
    stop = summary["stop"]
    if len(steps) > summary["max_steps"] or (end and end != stop):
        raise ValueError("inconsistent termination")
    if not end and stop not in ("budget", "call_budget", "error"):
        raise ValueError("unknown stop reason")
    if stop == "budget" and len(steps) != summary["max_steps"]:
        raise ValueError("incomplete episode")
    if not decisions:
        raise ValueError("missing decisions")
    remaining = summary["max_steps"]
    for i, d in enumerate(decisions):
        if d.system is not None and (
            d.system.tick != summary["max_steps"] - remaining or d.proposed > 1
        ):
            raise ValueError("inconsistent control tick")
        if d.proposed > remaining or (not counts[i] and stop not in ("call_budget", "error")):
            raise ValueError("invalid action budget")
        remaining -= counts[i]
        if counts[i] > d.proposed or (
            i < len(decisions) - 1 and (not counts[i] or counts[i] != d.proposed)
        ):
            raise ValueError("incorrect decision length")
    error = summary.get("error")
    if error is not None and not isinstance(error, str):
        raise ValueError("invalid error label")
    episode = Episode(
        summary["task"],
        summary["seed"],
        summary["max_steps"],
        summary["model"],
        summary["harness"],
        summary["environment"],
        _obs(raw["initial"]),
        tuple(decisions),
        tuple(steps),
        stop,
        limit,
        error,
        summary.get("metrics"),
    )
    if (limit is not None and episode.model_calls > limit) or (
        stop == "call_budget" and limit != episode.model_calls
    ):
        raise ValueError("inconsistent model budget")
    totals = episode.summary()
    for field in ("decision_ms", "env_ms"):
        if not math.isclose(_time(summary[field]), totals[field], abs_tol=0.001):
            raise ValueError("inconsistent elapsed time")
    if (
        len(steps) != summary["steps"]
        or episode.model_calls != summary["model_calls"]
        or episode.success is not summary["success"]
        or not math.isclose(
            episode.total_reward, summary["total_reward"], rel_tol=1e-12, abs_tol=1e-12
        )
    ):
        raise ValueError("inconsistent summary")
    return episode


def read_episode(path: Path) -> Episode:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        finite_json(raw)
        return _read(raw)
    except ContractError:
        raise
    except (
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        OverflowError,
        RecursionError,
    ) as exc:
        raise ContractError(
            "Invalid recording. Check the trace structure, decisions and totals"
        ) from exc
