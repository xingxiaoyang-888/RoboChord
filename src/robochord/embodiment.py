"""A policy-facing view over the sensing and action spaces of one simulator."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import Protocol

from .contracts import Action, ContractError, Environment, Observation, Tool, Transition, Turn
from .control import ReachControl, _xyz
from .validation import ActionSpace, check_result, observation, positive


class Embodiment(Protocol):
    """Translate one robot's interface. Stateful adapters may add reset(*, seed)."""

    def tools(self, native: tuple[Tool, ...]) -> tuple[Tool, ...]:
        """Declare the tools available to the harness for this episode."""
        ...

    def observe(self, native: Observation) -> Observation:
        """Select or transform the sensors that the policy should receive."""
        ...

    def act(self, action: Action, native: Observation) -> Action:
        """Translate a policy action using the latest native sensor reading."""
        ...


def _name(obj: object) -> str:
    label = getattr(obj, "label", None)
    return label if isinstance(label, str) and label.strip() else type(obj).__name__


class EmbodiedEnv:
    """Wrap a simulator. Each public step advances it by exactly one native step."""

    def __init__(self, env: Environment, embodiment: Embodiment) -> None:
        if not all(
            callable(getattr(embodiment, key, None)) for key in ("tools", "observe", "act")
        ):
            raise ContractError("An embodiment must implement tools, observe and act")
        if hasattr(embodiment, "reset") and not callable(embodiment.reset):
            raise ContractError("Embodiment reset must be callable")
        self._env = env
        self._embodiment = embodiment
        self._closed = False
        self._feedback: Observation | None = None
        self._last_native_action: Action | None = None
        self._tools: tuple[Tool, ...] = ()
        self.task = getattr(env, "task", "")
        self.label = f"{_name(env)} / {_name(embodiment)}"

    def _configure(self) -> None:
        native = deepcopy(self._env.tools)
        if not isinstance(native, tuple):
            raise ContractError("Environment tools must be a tuple of Tool objects")
        self._native_space = ActionSpace(native)
        public = self._embodiment.tools(deepcopy(native))
        if not isinstance(public, tuple):
            raise ContractError("Embodiment tools must be a tuple of Tool objects")
        tools = deepcopy(public)
        self._public_space = ActionSpace(tools)
        self._tools = tools

    @property
    def tools(self) -> tuple[Tool, ...]:
        if not self._tools:
            self._configure()
        return deepcopy(self._tools)

    @property
    def last_native_action(self) -> Action | None:
        """Most recent command validated and executed during this episode."""
        return deepcopy(self._last_native_action)

    def _observe(self, native: Observation, *, done: bool) -> Observation:
        # The adapter can edit its input freely. The next command still sees the raw reading.
        view = observation(self._embodiment.observe(deepcopy(native)))
        if not done:
            self._feedback = deepcopy(native)
        return deepcopy(view)

    def reset(self, *, seed: int) -> Observation:
        if self._closed:
            raise RuntimeError("Cannot reset a closed EmbodiedEnv")
        positive(seed, "seed", allow_zero=True)
        self._feedback = None
        self._last_native_action = None
        self._tools = ()
        reset = getattr(self._embodiment, "reset", None)
        if reset is not None:
            reset(seed=seed)
        native = observation(self._env.reset(seed=seed))
        self._configure()
        return self._observe(native, done=False)

    def step(self, action: Action) -> Transition:
        if self._closed:
            raise RuntimeError("Cannot step a closed EmbodiedEnv")
        if self._feedback is None:
            raise RuntimeError("Reset EmbodiedEnv before stepping")
        self._public_space.check([action], 1)
        # A stateful translation or simulator step can fail after advancing its own state.
        # Require a reset before another attempt in that case.
        native, self._feedback = self._feedback, None
        command = deepcopy(self._embodiment.act(deepcopy(action), native))
        self._native_space.check([command], 1)
        result = self._env.step(deepcopy(command))
        check_result(result)
        self._last_native_action = command
        done = result.terminated or result.truncated or result.success is True
        return replace(result, observation=self._observe(result.observation, done=done))

    def close(self) -> None:
        if not self._closed:
            self._feedback = None
            self._closed = True
            self._env.close()


class ReachEmbodiment:
    """Present the same world-space XYZ task to FetchReach and PandaReach policies."""

    def __init__(self, gain: float = 0.8) -> None:
        self._control = ReachControl(gain)
        self.label = f"ReachEmbodiment(gain={gain})"

    def tools(self, native: tuple[Tool, ...]) -> tuple[Tool, ...]:
        return self._control.targets(native)

    def observe(self, native: Observation) -> Observation:
        state = native.state
        if state.get("environment") not in ("FetchReach-v4", "PandaReach-v0"):
            raise ContractError("ReachEmbodiment supports FetchReach-v4 and PandaReach-v0")
        keys = ("gripper_xyz", "achieved_goal", "desired_goal")
        return Observation({name: _xyz(state.get(name), name) for name in keys}, native.image)

    def act(self, action: Action, native: Observation) -> Action:
        # ReachControl uses only the measured pose and absolute target for this step.
        turn = Turn("Reach the target", native, (), (), 1)
        return self._control.control(turn, action, fresh=True)
