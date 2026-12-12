"""A multi-rate harness. The simulator owns the clock, models own their replies."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial
from threading import Event

from .contracts import Action, ContractError, Request, Turn
from .control import Controller, NativeControl
from .episode import SystemTick
from .hierarchy import _DELEGATE, Proposer
from .validation import ActionSpace, positive


@dataclass(frozen=True)
class Schedule:
    """Integer rates in logical time. One control tick advances the environment once."""

    control_hz: int = 10
    policy_hz: int = 10
    planner_hz: int | None = None
    chunk: int = 1
    replanning: str = "periodic"
    mode: str = "synchronous"
    interruptible: bool = True
    action_buffer: bool = True

    def __post_init__(self) -> None:
        try:
            positive(self.control_hz, "control_hz")
            positive(self.policy_hz, "policy_hz")
            positive(self.chunk, "chunk")
            if self.planner_hz is not None:
                positive(self.planner_hz, "planner_hz")
        except ValueError as exc:
            raise ContractError(str(exc)) from exc
        if (self.planner_hz or 0) > self.policy_hz or self.policy_hz > self.control_hz:
            raise ContractError("Expected planner_hz <= policy_hz <= control_hz")
        if self.replanning not in ("periodic", "event_driven", "hybrid"):
            raise ContractError("Choose periodic, event_driven or hybrid replanning")
        if self.mode not in ("synchronous", "asynchronous"):
            raise ContractError("Choose synchronous or asynchronous mode")
        if type(self.interruptible) is not bool or type(self.action_buffer) is not bool:
            raise ContractError("interruptible and action_buffer must be booleans")
        if self.planner_hz is None and (
            self.mode == "asynchronous" or self.replanning != "periodic"
        ):
            raise ContractError("Asynchronous or event-driven planning requires System 2")

    def due(self, tick: int, hz: int) -> bool:
        """First control tick on or after each requested boundary, without drift."""
        return tick == 0 or tick * hz // self.control_hz > (tick - 1) * hz // self.control_hz


@dataclass(frozen=True)
class SystemModels:
    """Route planning and policy requests to independently replaceable adapters."""

    policy: Proposer
    planner: Proposer | None = None

    @property
    def label(self) -> str:
        parts = []
        for role, member in (("system2", self.planner), ("system1", self.policy)):
            if member is not None:
                name = getattr(member, "label", None)
                parts.append(f"{role}={name if isinstance(name, str) else type(member).__name__}")
        return ", ".join(parts)

    def propose(self, request: Request) -> Sequence[Action]:
        if request.role == "system1":
            return self.policy.propose(request)
        if request.role == "system2" and self.planner is not None:
            return self.planner.propose(request)
        raise ContractError("Missing model for requested system role")


class GoalPlanner:
    """Offline wiring check that delegates the original instruction unchanged."""

    def propose(self, request: Request) -> list[Action]:
        return [Action("delegate", {"instruction": request.turn.task})]


class System210:
    """Schedule subgoals, buffered targets and one feedback action per observation."""

    def __init__(
        self,
        controller: Controller | None = None,
        *,
        control_hz: int = 10,
        policy_hz: int = 10,
        planner_hz: int | None = None,
        chunk: int = 1,
        replanning: str = "periodic",
        mode: str = "synchronous",
        interruptible: bool = True,
        action_buffer: bool = True,
    ) -> None:
        self.schedule = Schedule(
            control_hz,
            policy_hz,
            planner_hz,
            chunk,
            replanning,
            mode,
            interruptible,
            action_buffer,
        )
        self.controller = NativeControl() if controller is None else controller
        if not all(
            callable(getattr(self.controller, name, None))
            for name in ("targets", "reset", "control")
        ):
            raise ContractError("A controller must implement targets, reset and control")
        if isinstance(self.controller, NativeControl) and policy_hz != control_hz:
            raise ContractError("NativeControl requires policy_hz == control_hz")
        self.last_tick: SystemTick | None = None
        self._delegate = ActionSpace((_DELEGATE,))
        self._pool: ThreadPoolExecutor | None = None
        self._pending: Future[Sequence[Action]] | None = None
        self._event = Event()
        self._buffer: deque[Action] = deque()
        self._target: Action | None = None
        self._deferred: str | None = None
        self._goal = ""
        self._signal = False
        self._forced = False
        self._issued = 0

    @property
    def label(self) -> str:
        s = self.schedule
        name = getattr(self.controller, "label", None)
        controller = name if isinstance(name, str) and name else type(self.controller).__name__
        return (
            f"System210({s.planner_hz or 'off'}/{s.policy_hz}/{s.control_hz} Hz, "
            f"{controller}, chunk={s.chunk if s.action_buffer else 1}, "
            f"{s.replanning}, {s.mode}, interruptible={s.interruptible})"
        )

    def request_replan(self) -> None:
        """Signal an event during an episode. Multiple outstanding events coalesce."""
        if self.schedule.replanning == "periodic":
            raise ContractError("Use event_driven or hybrid to request replanning")
        self._event.set()

    def close(self) -> None:
        """Drain the single background worker. An unused final proposal is discarded."""
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
        self._pool = self._pending = None

    def _reset(self, turn: Turn) -> None:
        self.close()
        self._goal = turn.task if self.schedule.planner_hz is None else ""
        self._event.clear()
        self._signal = self._forced = False
        self._target = self._deferred = None
        self._buffer.clear()
        self.controller.reset()
        self._tools = deepcopy(self.controller.targets(deepcopy(turn.tools)))
        self._space = ActionSpace(self._tools)

    def _accept(self, proposal: Sequence[Action], forced: bool, events: list[str]) -> None:
        self._delegate.check(proposal, 1)
        goal = proposal[0].arguments["instruction"]
        if goal == self._goal and not forced:
            # The newest proposal supersedes any change still waiting for a boundary.
            self._deferred = None
            events.append("goal unchanged")
        elif self._target is not None and not self.schedule.interruptible:
            self._deferred = goal
            events.append("goal deferred")
        else:
            if self._buffer:
                self._buffer.clear()
                events.append("buffer cleared")
            self._target = None
            if self._goal == goal:
                events.append("goal refreshed")
            else:
                events.append("goal changed" if self._goal else "goal set")
            self._goal = goal

    def _plan(self, turn: Turn, model: Proposer, tick: int, events: list[str]) -> None:
        s = self.schedule
        if s.planner_hz is None:
            return
        signal = turn.observation.state.get("replan") is True
        if signal and not self._signal and s.replanning != "periodic":
            self.request_replan()
        self._signal = signal
        if self._pending is not None:
            if not self._pending.done():
                events.append("plan pending")
                return
            result, self._pending = self._pending, None
            events.append(f"plan returned from tick {self._issued}")
            if self._event.is_set():
                events.append("stale plan discarded")
            else:
                self._accept(result.result(), self._forced, events)
        periodic = s.replanning != "event_driven" and s.due(tick, s.planner_hz)
        if self._goal and not (periodic or self._event.is_set()):
            return
        if self._goal and s.mode == "asynchronous" and turn.remaining == 1:
            # A new background reply cannot be observed before this episode's deadline.
            return
        self._forced = self._event.is_set()
        if self._forced:
            self._event.clear()
        events.append("replan requested" if self._forced else "plan requested")
        capabilities = ", ".join(tool.name for tool in self._tools)
        context = f"Policy targets: {capabilities}."
        if self._goal:
            context += f" Current subgoal: {self._goal}"
        request = Request(
            deepcopy(replace(turn, tools=(_DELEGATE,))), instruction=context, role="system2"
        )
        if not self._goal or s.mode == "synchronous":
            self._accept(model.propose(request), self._forced, events)
            return
        # Reserve budget and trace attribution on the calling thread, before dispatch.
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="robochord-s2")
        reserve = getattr(model, "reserve", None)
        call: Callable[[], Sequence[Action]] = (
            reserve(request) if callable(reserve) else partial(model.propose, request)
        )
        self._issued = tick
        self._pending = self._pool.submit(call)

    def _next(self, turn: Turn, model: Proposer, events: list[str]) -> Action:
        if not self._buffer:
            if self._deferred is not None:
                self._goal, self._deferred = self._deferred, None
                events.append("deferred goal applied")
            s = self.schedule
            # Count usable target slots, including an immediate off-grid interruption.
            tick = len(turn.history)
            last = tick + turn.remaining - 1
            slots = 1 + last * s.policy_hz // s.control_hz - tick * s.policy_hz // s.control_hz
            horizon = min(slots, s.chunk) if s.action_buffer else 1
            policy_turn = replace(turn, task=self._goal, tools=self._tools)
            events.append("policy requested")
            targets = deepcopy(
                model.propose(Request(deepcopy(policy_turn), horizon, role="system1"))
            )
            self._space.check(targets, horizon)
            self._buffer.extend(targets)
        return self._buffer.popleft()

    def decide(self, turn: Turn, model: Proposer) -> Sequence[Action]:
        tick = len(turn.history)
        events: list[str] = []
        fresh = False
        s = self.schedule
        try:
            if tick == 0:
                self._reset(turn)
            self._plan(turn, model, tick, events)
            if self._target is None or s.due(tick, s.policy_hz):
                self._target = None
                self._target = self._next(turn, model, events)
                fresh = True
            events.append("target updated" if fresh else "tracking")
            action = self.controller.control(turn, deepcopy(self._target), fresh=fresh)
            return [action]
        finally:
            self.last_tick = SystemTick(
                tick,
                s.control_hz,
                self._goal,
                deepcopy(self._target),
                fresh,
                len(self._buffer),
                tuple(events),
            )
