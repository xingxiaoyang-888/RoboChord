"""Run user-provided agent factories on paired seeds, keeping cases isolated."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import mean
from typing import Any

from .contracts import Observation, State
from .evaluation import Metric, evaluate, summarize_metrics, validate_metrics, validate_scores
from .runtime import Agent, _label
from .validation import positive


def _versions() -> State:
    result = {}
    for package in (
        "robochord",
        "gymnasium",
        "gymnasium-robotics",
        "mujoco",
        "numpy",
        "httpx",
        "pybullet",
        "mani-skill",
        "isaaclab",
        "torch",
        "transformers",
        "lerobot",
    ):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            pass
    return result


def _fingerprint(environment: str, initial: Observation) -> str:
    # Never compare different starting states under the same seed without telling the user.
    payload = json.dumps([environment, initial.state], sort_keys=True, allow_nan=False)
    digest = hashlib.sha256(payload.encode("utf-8"))
    if initial.image is not None:
        digest.update(initial.image)
    return digest.hexdigest()


def _check_initial(expected: str, label: str, seed: int, case: str, initial: Observation) -> None:
    if _fingerprint(label, initial) != expected:
        raise ValueError(f"Initial observations or environments differ for seed {seed} ({case})")


def _paired_metrics(rows: list[State], baseline: list[State]) -> State:
    """Use only seeds with scores on both sides for each metric's paired difference."""
    summary = summarize_metrics(rows)
    if not summary:
        return {}
    reference = {row["seed"]: row.get("metrics", {}) for row in baseline}
    for name, stats in summary.items():
        differences = []
        for row in rows:
            left = reference[row["seed"]].get(name)
            right = row.get("metrics", {}).get(name)
            if left is not None and right is not None:
                differences.append(right - left)
        delta = mean(differences) if differences else None
        validate_scores({name: delta})
        stats.update(paired=len(differences), delta=delta)
    return summary


@dataclass(frozen=True)
class Comparison:
    """One row per case and seed. Per-step observations stay on disk when requested."""

    rows: tuple[State, ...]
    versions: State

    def summary(self) -> list[State]:
        grouped: dict[str, list[State]] = {}
        for row in self.rows:
            grouped.setdefault(row["case"], []).append(row)
        baseline = next(iter(grouped.values()))
        result = []
        for name, rows in grouped.items():
            scores = [r["success"] for r in rows if r["success"] is not None]
            pairs = [
                (a["success"], b["success"])
                for a, b in zip(baseline, rows, strict=True)
                if a["success"] is not None and b["success"] is not None
            ]
            result.append(
                {
                    "case": name,
                    "episodes": len(rows),
                    "scored": len(scores),
                    "successes": sum(scores) if scores else None,
                    "success_rate": mean(scores) if scores else None,
                    "mean_steps": mean(r["steps"] for r in rows),
                    "mean_calls": mean(r["model_calls"] for r in rows),
                    "mean_reward": mean(r["total_reward"] for r in rows),
                    "mean_decision_ms": mean(r["decision_ms"] for r in rows),
                    "paired": len(pairs),
                    "wins": sum(not a and b for a, b in pairs),
                    "losses": sum(a and not b for a, b in pairs),
                    "call_delta": mean(
                        r["model_calls"] - b["model_calls"]
                        for r, b in zip(rows, baseline, strict=True)
                    ),
                }
            )
            if metrics := _paired_metrics(rows, baseline):
                result[-1]["metrics"] = metrics
        return result

    def as_dict(self) -> State:
        return {
            "schema_version": 1,
            "baseline": self.rows[0]["case"],
            "summary": self.summary(),
            **asdict(self),
        }


def compare(
    task: str,
    cases: Mapping[str, Callable[[], Agent[Any]]],
    *,
    seeds: Iterable[int] = (0, 1, 2),
    max_steps: int = 50,
    max_calls: int | None = None,
    output: str | Path | None = None,
    metrics: Mapping[str, Metric] | None = None,
) -> Comparison:
    """Build a fresh Agent per case/seed. The first case is the paired baseline.

    When output is supplied it must be empty. Preserve completed traces and any
    partial episode on error, then re-raise instead of retrying paid requests.
    Optional metrics read isolated episode copies after each run. A failed
    metric leaves the original episode available for offline scoring.
    """
    ids = tuple(seeds)
    if not ids or not cases or any(not isinstance(k, str) or not k.strip() for k in cases):
        raise ValueError("Supply at least one seed and one named case")
    for seed in ids:
        positive(seed, "seed", allow_zero=True)
    if len(set(ids)) != len(ids):
        raise ValueError("Use unique seeds for paired comparisons")
    positive(max_steps, "max_steps")
    if max_calls is not None:
        positive(max_calls, "max_calls", allow_zero=True)
    if metrics is not None:
        validate_metrics(metrics)
        metrics = dict(metrics)
    root = Path(output) if output is not None else None
    if root:
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            raise ValueError(f"Choose an empty comparison directory: {root}")
    rows = []
    for seed in ids:
        first = None
        for i, (name, factory) in enumerate(cases.items()):
            filename = f"case-{i + 1:02d}-seed-{seed}.json"
            with factory() as agent:
                episode = None
                try:
                    check: Callable[[Observation], None] | None = (
                        partial(_check_initial, first, _label(agent.env), seed, name)
                        if first
                        else None
                    )
                    episode = agent.run(
                        task,
                        seed=seed,
                        max_steps=max_steps,
                        max_calls=max_calls,
                        check_initial=check,
                    )
                    if metrics:
                        episode = replace(episode, metrics=evaluate(episode, metrics))
                finally:
                    recording = episode if episode is not None else agent.last_episode
                    if root and recording is not None:
                        recording.save(root / filename, images=True)
            if first is None:
                first = _fingerprint(episode.environment, episode.initial)
            rows.append(
                {
                    "case": name,
                    "initial_sha256": first,
                    "trace": filename if root else None,
                    **episode.summary(),
                }
            )
    comparison = Comparison(tuple(rows), _versions())
    if root:
        (root / "comparison.json").write_text(
            json.dumps(comparison.as_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return comparison
