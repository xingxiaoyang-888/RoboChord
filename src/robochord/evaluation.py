"""Compute comparable episode metrics from either live results or portable recordings."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from itertools import pairwise
from statistics import mean
from typing import TYPE_CHECKING

from .contracts import State

if TYPE_CHECKING:
    from .episode import Episode

Score = float | int | None
Metric = Callable[["Episode"], Score]


def _name(name: object) -> None:
    if not isinstance(name, str) or not name or name.strip() != name or not name.isprintable():
        raise ValueError("Use nonempty printable metric names without surrounding whitespace")


def validate_metrics(metrics: Mapping[str, Metric]) -> None:
    """Check bindings before spending model calls or opening a simulator."""
    if not isinstance(metrics, Mapping):
        raise ValueError("Expected a mapping of metric names to functions")
    for name, metric in metrics.items():
        _name(name)
        if not callable(metric):
            raise ValueError(f"Metric {name!r} must be callable")


def validate_scores(scores: object) -> None:
    """Accept ordinary finite JSON numbers or null for a missing measurement."""
    if not isinstance(scores, dict):
        raise ValueError("Expected a dictionary of metric scores")
    for name, value in scores.items():
        _name(name)
        if value is None:
            continue
        try:
            if type(value) in (int, float) and math.isfinite(value):
                continue
        except OverflowError:
            pass
        raise ValueError(f"Metric {name!r} must return a finite int, float or None")


def evaluate(episode: Episode, metrics: Mapping[str, Metric]) -> dict[str, Score]:
    """Score an isolated copy per metric. Results never modify the input episode."""
    validate_metrics(metrics)
    scores: dict[str, Score] = {}
    for name, metric in tuple(metrics.items()):
        value = metric(deepcopy(episode))
        validate_scores({name: value})
        scores[name] = value
    return scores


def summarize_metrics(rows: Iterable[State]) -> State:
    """Count and average available observations, retaining entirely missing metrics."""
    samples: dict[str, list[float | int]] = {}
    for row in rows:
        scores = row.get("metrics", {})
        validate_scores(scores)
        for name, score in scores.items():
            values = samples.setdefault(name, [])
            if score is not None:
                values.append(score)
    return {
        name: {"count": len(values), "mean": mean(values) if values else None}
        for name, values in samples.items()
    }


def _action_switches(episode: Episode) -> int:
    return sum(a.action.name != b.action.name for a, b in pairwise(episode.steps))


def _inference_fraction(episode: Episode) -> float | None:
    decisions = episode.decisions
    if not decisions:
        return None
    return sum(d.model_calls > 0 for d in decisions) / len(decisions)


def _first_positive_step(episode: Episode) -> int | None:
    return next((i for i, step in enumerate(episode.steps, 1) if step.reward > 0), None)


def _calls_per_step(episode: Episode) -> float | None:
    return episode.model_calls / len(episode.steps) if episode.steps else None


BUILTIN_METRICS: dict[str, Metric] = {
    "action_switches": _action_switches,
    "inference_fraction": _inference_fraction,
    "first_positive_step": _first_positive_step,
    "calls_per_step": _calls_per_step,
}
