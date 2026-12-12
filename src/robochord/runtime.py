"""Run an episode with separate budgets for model calls and simulator steps."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from time import perf_counter
from typing import Generic

from .contracts import (
    Environment,
    Harness,
    Model,
    Observation,
    ReplyT,
    Request,
    Turn,
)
from .embodiment import EmbodiedEnv
from .episode import Decision, Episode, Step
from .graph import GraphHarness, ModelRouter
from .hierarchy import Hierarchical
from .skills import SkillHarness
from .system210 import System210
from .validation import ActionSpace, check_result, observation, positive


class _CallLimit(Exception):
    """Internal signal. No model request was sent."""


@dataclass
class _MeteredModel(Generic[ReplyT]):
    inner: Model[ReplyT]
    limit: int | None
    calls: int = 0
    roles: list[str] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)

    def propose(self, request: Request) -> ReplyT:
        return self.reserve(request)()

    def reserve(self, request: Request) -> Callable[[], ReplyT]:
        """Charge the decision which issues a request, even when it runs in a worker."""
        if self.limit is not None and self.calls >= self.limit:
            raise _CallLimit
        self.calls += 1
        if isinstance(self.inner, ModelRouter):
            # Persist only explicitly registered aliases, never arbitrary request data.
            self.aliases.append(request.role if request.role in self.inner.names else "unknown")
            self.roles.append("model")
        else:
            self.roles.append(
                request.role
                if request.role
                in ("planner", "executor", "verifier", "system2", "system1", "system0")
                else "model"
            )
        return partial(self.inner.propose, request)


def _label(component: object) -> str:
    # Never stringify a client. Its repr may contain request headers.
    label = getattr(component, "label", None)
    return label if isinstance(label, str) and label else type(component).__name__


@dataclass
class Agent(Generic[ReplyT]):
    model: Model[ReplyT]
    harness: Harness[ReplyT]
    env: Environment
    last_episode: Episode | None = field(default=None, init=False, repr=False)

    def __enter__(self) -> Agent[ReplyT]:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        if isinstance(self.harness, System210):
            self.harness.close()
        self.env.close()

    def run(
        self,
        task: str,
        *,
        seed: int = 0,
        max_steps: int = 50,
        max_calls: int | None = None,
        check_initial: Callable[[Observation], None] | None = None,
    ) -> Episode:
        """Execute one task. On error, re-raise and retain any partial run in last_episode."""
        self.last_episode = None
        positive(max_steps, "max_steps")
        positive(seed, "seed", allow_zero=True)
        if max_calls is not None:
            positive(max_calls, "max_calls", allow_zero=True)
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must not be empty")

        initial = obs = deepcopy(observation(self.env.reset(seed=seed)))
        if check_initial is not None:
            check_initial(deepcopy(initial))
        tools = deepcopy(tuple(self.env.tools))
        space = ActionSpace(tools)
        steps: list[Step] = []
        decisions: list[Decision] = []
        meter = _MeteredModel(self.model, max_calls)

        def finish(stop: str, error: str | None = None) -> Episode:
            self.last_episode = Episode(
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
                max_calls,
                error,
            )
            return self.last_episode

        stage = "decision"
        try:
            while len(steps) < max_steps:
                remaining = max_steps - len(steps)
                # A harness may edit its copy of the observation and history without
                # changing the recording, environment, or validation rules.
                turn = deepcopy(Turn(task, obs, tools, tuple(s.action for s in steps), remaining))
                stage = "decision"
                before = meter.calls
                proposed = 0
                index = len(decisions)
                start = perf_counter()
                try:
                    plan = self.harness.decide(turn, meter)
                    stage = "action validation"
                    space.check(plan, remaining)
                    batch = tuple(deepcopy(action) for action in plan)
                    proposed = len(batch)
                finally:
                    skill = (
                        deepcopy(self.harness.last_skill)
                        if isinstance(self.harness, (SkillHarness, Hierarchical))
                        else None
                    )
                    decisions.append(
                        Decision(
                            meter.calls - before,
                            proposed,
                            (perf_counter() - start) * 1000,
                            skill,
                            tuple(meter.roles[before:]),
                            self.harness.last_tick
                            if isinstance(self.harness, System210)
                            else None,
                            self.harness.last_path
                            if isinstance(self.harness, GraphHarness)
                            else (),
                            tuple(meter.aliases[before:]),
                        )
                    )

                for item in batch:
                    stage = "environment step"
                    start = perf_counter()
                    result = self.env.step(deepcopy(item))
                    elapsed = (perf_counter() - start) * 1000
                    check_result(result)
                    obs = deepcopy(result.observation)
                    steps.append(
                        Step(
                            index,
                            item,
                            obs,
                            float(result.reward),
                            result.terminated,
                            result.truncated,
                            result.success,
                            elapsed,
                            self.env.last_native_action
                            if isinstance(self.env, EmbodiedEnv)
                            else None,
                        )
                    )
                    if result.success:
                        return finish("success")
                    if result.terminated:
                        return finish("terminated")
                    if result.truncated:
                        return finish("truncated")
        except _CallLimit:
            return finish("call_budget")
        except (Exception, KeyboardInterrupt) as exc:
            # Third-party exception messages can contain URLs, credentials or raw replies.
            finish("error", f"{type(exc).__name__} during {stage}")
            raise
        finally:
            if isinstance(self.harness, System210):
                self.harness.close()
        return finish("budget")
