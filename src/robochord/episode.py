"""Portable traces. No credentials, model clients or executable objects are serialized."""

from __future__ import annotations

import base64
import json
from dataclasses import asdict, dataclass
from importlib.resources import files
from pathlib import Path

from .contracts import Action, Observation, State


@dataclass(frozen=True)
class Step:
    decision: int
    action: Action
    observation: Observation
    reward: float
    terminated: bool
    truncated: bool
    success: bool | None
    env_ms: float
    native_action: Action | None = None


@dataclass(frozen=True)
class SystemTick:
    """One scheduled control tick, including any partial work before a stop."""

    tick: int
    frequency: int
    goal: str
    target: Action | None
    fresh: bool
    buffered: int
    events: tuple[str, ...]


@dataclass(frozen=True)
class Decision:
    model_calls: int
    proposed: int
    elapsed_ms: float
    skill: Action | None = None
    roles: tuple[str, ...] = ()
    system: SystemTick | None = None
    path: tuple[str, ...] = ()
    calls: tuple[str, ...] = ()


@dataclass(frozen=True)
class Episode:
    task: str
    seed: int
    max_steps: int
    model: str
    harness: str
    environment: str
    initial: Observation
    decisions: tuple[Decision, ...]
    steps: tuple[Step, ...]
    stop: str
    max_calls: int | None = None
    error: str | None = None
    metrics: dict[str, float | int | None] | None = None

    @property
    def success(self) -> bool | None:
        if not self.steps or self.stop == "error":
            return None
        return self.steps[-1].success

    @property
    def model_calls(self) -> int:
        return sum(d.model_calls for d in self.decisions)

    @property
    def total_reward(self) -> float:
        return sum(s.reward for s in self.steps)

    def summary(self) -> State:
        return {
            **({"metrics": dict(self.metrics)} if self.metrics else {}),
            "task": self.task,
            "seed": self.seed,
            "max_steps": self.max_steps,
            "max_calls": self.max_calls,
            "error": self.error,
            "model": self.model,
            "harness": self.harness,
            "environment": self.environment,
            "stop": self.stop,
            "success": self.success,
            "steps": len(self.steps),
            "model_calls": self.model_calls,
            "total_reward": self.total_reward,
            "decision_ms": round(sum(d.elapsed_ms for d in self.decisions), 3),
            "env_ms": round(sum(s.env_ms for s in self.steps), 3),
        }

    def as_dict(self, *, images: bool = False) -> State:
        def encode(obs: Observation) -> State:
            result: State = {"state": obs.state}
            if images and obs.image is not None:
                result["jpeg"] = base64.b64encode(obs.image).decode("ascii")
            return result

        def encode_step(step: Step) -> State:
            result = asdict(step)
            result["observation"] = encode(step.observation)
            if step.native_action is None:
                del result["native_action"]
            return result

        def encode_decision(d: Decision) -> State:
            result = asdict(d)
            result["roles"] = list(d.roles)
            for name in ("path", "calls"):
                if result[name]:
                    result[name] = list(result[name])
                else:
                    del result[name]
            if d.system is None:
                del result["system"]
            else:
                result["system"]["events"] = list(d.system.events)
            return result

        return {
            "schema_version": 1,
            "summary": self.summary(),
            "initial": encode(self.initial),
            "decisions": [encode_decision(d) for d in self.decisions],
            "steps": [encode_step(step) for step in self.steps],
        }

    @classmethod
    def load(cls, path: str | Path) -> Episode:
        """Read and validate a version 1 recording without loading a model or simulator."""
        from .recording import read_episode

        return read_episode(Path(path))

    def save(self, path: str | Path, *, images: bool = False) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(self.as_dict(images=images), ensure_ascii=False, allow_nan=False, indent=2)
            + "\n",
            encoding="utf-8",
        )

    def report(self, path: str | Path) -> None:
        """Write one self-contained interactive HTML replay; never run user-supplied HTML."""
        out = Path(path)
        template = files("robochord").joinpath("report.html").read_text(encoding="utf-8")
        payload = json.dumps(self.as_dict(images=True), ensure_ascii=True, allow_nan=False)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            template.replace("__EPISODE__", payload.replace("<", r"\u003c")), encoding="utf-8"
        )
