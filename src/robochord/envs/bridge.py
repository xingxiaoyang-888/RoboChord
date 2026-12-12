"""One batched simulator instance per episode, with optional Isaac Sim app ownership."""

from __future__ import annotations

import io
import math
import re
from collections.abc import Mapping
from contextlib import ExitStack
from typing import Any

from ..contracts import Action, ContractError, Observation, Tool, Transition
from ..validation import ActionSpace, positive
from .robotics import _controls, _plain


def _single(value: Any) -> Any:
    """Strip the leading simulator batch, including nested policy dictionaries."""
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise ContractError("Expected string observation keys")
        return {k: _single(v) for k, v in value.items()}
    items = _plain(value)
    if not isinstance(items, list) or len(items) != 1:
        raise ContractError("Expected one batched observation per sensor")
    return items[0]


def _number(value: Any, field: str) -> float | int | bool:
    value = _plain(value)
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    if type(value) not in (int, float, bool):
        raise ContractError(f"Expected one scalar for {field}")
    return value


def _flag(value: Any, field: str) -> bool:
    value = _number(value, field)
    if value not in (0, 1):
        raise ContractError(f"Expected a boolean, 0 or 1 for {field}")
    return bool(value)


def _jpeg(frame: Any) -> bytes:
    import numpy as np
    from PIL import Image

    if hasattr(frame, "detach"):
        frame = frame.detach().cpu().numpy()
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or not frame.size:
        raise ContractError("Expected non-empty uint8 camera pixels")
    if frame.ndim == 4 and frame.shape[0] == 1:
        frame = frame[0]
    if frame.ndim != 3 or frame.shape[-1] not in (3, 4):
        raise ContractError("Expected one RGB or RGBA camera frame")
    with io.BytesIO() as buf:
        Image.fromarray(frame[:, :, :3]).save(buf, format="JPEG", quality=89)
        return buf.getvalue()


def _action_tool(base: Any, limit: float) -> tuple[int, Tool]:
    import gymnasium as gym
    import numpy as np

    if type(limit) not in (float, int) or not math.isfinite(limit) or limit <= 0:
        raise ValueError("unbounded_limit must be finite and positive")
    space = getattr(base, "single_action_space", None)
    if not isinstance(space, gym.spaces.Box) or space.dtype != np.float32:
        raise ValueError("Expected a float32 single_action_space Box")
    # Isaac Lab's manager-based control space can be (-inf, inf). Cap only the
    # missing endpoints and validate every command without scaling or clipping.
    low = np.where(np.isneginf(space.low), -limit, space.low)
    high = np.where(np.isposinf(space.high), limit, space.high)
    bounded = gym.spaces.Box(low, high, dtype=space.dtype)
    return _controls(bounded, "batched")


class TensorBridge:
    """Wrap and own a Gym-style torch environment. Keep an external app alive."""

    def __init__(
        self,
        env: Any,
        label: str,
        *,
        rgb: bool = False,
        app: Any = None,
        autoreset: bool = False,
        unbounded_limit: float = 1.0,
    ) -> None:
        self._cleanup = ExitStack()
        self._env = env
        self._app = app
        self._autoreset = autoreset
        self._closed = False
        self._ready = False
        self.rgb = rgb
        self.label = label
        self.task = f"Run the {label} task."
        try:
            base = env.unwrapped
            if base.num_envs != 1:
                raise ValueError("TensorBridge requires num_envs=1")
            self.device = base.device
            self.dim, tool = _action_tool(base, unbounded_limit)
            self.tools = (tool,)
            self._controls = ActionSpace(self.tools)
        except BaseException:
            env.close()
            raise

    def _observe(self, raw: Any, *, autoreset: bool = False) -> Observation:
        # In Isaac Lab only the policy group is public. Never send critic state.
        if isinstance(raw, Mapping) and "policy" in raw:
            raw = raw["policy"]
        elif isinstance(raw, Mapping) and "critic" in raw:
            raise ContractError("Expected a policy observation group alongside critic")
        state = {"environment": self.label, "observation": _single(raw)}
        if autoreset:
            state["autoreset"] = True
        image = _jpeg(self._env.render()) if self.rgb else None
        return Observation(state, image)

    def _check_running(self) -> None:
        if self._closed:
            raise RuntimeError("TensorBridge is closed")
        if self._app is not None and not self._app.is_running():
            raise RuntimeError("Isaac Sim is no longer running")

    def reset(self, *, seed: int) -> Observation:
        self._check_running()
        self._ready = False
        positive(seed, "seed", allow_zero=True)
        raw, _ = self._env.reset(seed=seed)
        obs = self._observe(raw)
        self._ready = True
        return obs

    def step(self, action: Action) -> Transition:
        self._check_running()
        if not self._ready:
            raise RuntimeError("Reset TensorBridge before stepping")
        self._controls.check([action], 1)
        import torch

        tensor = torch.tensor(
            [action.arguments["values"]], dtype=torch.float32, device=self.device
        )
        # If a call or conversion fails, require a reset before reusing this instance.
        self._ready = False
        raw, reward, term, trunc, info = self._env.step(tensor)
        score = _number(reward, "reward")
        if isinstance(score, bool):
            raise ContractError("Expected a numeric reward")
        terminated = _flag(term, "terminated")
        truncated = _flag(trunc, "truncated")
        success = info.get("success", info.get("is_success"))
        result = None if success is None else _flag(success, "success")
        ended = terminated or truncated
        # Isaac Lab resets completed slots inside step(). Do not reinterpret a
        # reset observation as terminal success or issue further controls.
        obs = self._observe(raw, autoreset=ended and self._autoreset)
        self._ready = not ended
        return Transition(obs, float(score), terminated, truncated, result)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._env.close()
            finally:
                self._cleanup.close()


def make_bridge(
    backend: str,
    task: str,
    *,
    rgb: bool = False,
    device: str = "cpu",
    app: Any = None,
    unbounded_limit: float = 1.0,
) -> TensorBridge:
    """Create a ManiSkill or Isaac Lab single-task bridge without importing either SDK at startup."""
    if not re.fullmatch(r"[\w./-]+-v[0-9]+", task):
        raise ValueError("Supply a registered task id such as PickCube-v1")
    if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", device):
        raise ValueError("Expected device cpu, cuda or cuda:N")
    if backend == "maniskill":
        if app is not None:
            raise ValueError("app is only valid for Isaac Lab")
        try:
            import gymnasium as gym
            import mani_skill.envs  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Install ManiSkill 3 and PyTorch in a dedicated environment"
            ) from exc
        renderer = device if device.startswith("cuda") else "gpu"
        try:
            env = gym.make(
                task,
                num_envs=1,
                obs_mode="state",
                sim_backend=device,
                render_backend=renderer if rgb else "none",
                render_mode="rgb_array" if rgb else None,
            )
        except RuntimeError as exc:
            if "failed to find a rendering device" not in str(exc).lower():
                raise
            raise ValueError(
                "ManiSkill could not create the scene. Some tasks require a renderer even "
                "for state observations. Configure Vulkan or try Empty-v1 without RGB."
            ) from exc
        return TensorBridge(env, f"{backend}/{task}", rgb=rgb, unbounded_limit=unbounded_limit)
    if backend != "isaaclab":
        raise ValueError("Expected maniskill or isaaclab")

    with ExitStack() as owned:
        try:
            if app is None:
                from isaaclab.app import AppLauncher

                app = AppLauncher(headless=True, enable_cameras=rgb, device=device).app
                owned.callback(app.close)
            if not app.is_running():
                raise RuntimeError("Isaac Sim is no longer running")
            # Task registration and Isaac imports need a running Kit application.
            import gymnasium as gym
            import isaaclab_tasks  # noqa: F401
            from isaaclab_tasks.utils import parse_env_cfg
        except ImportError as exc:
            raise ImportError(
                "Run in the Isaac Lab Python environment with Isaac Sim installed"
            ) from exc
        cfg = parse_env_cfg(task, device=device, num_envs=1)
        env = gym.make(task, cfg=cfg, render_mode="rgb_array" if rgb else None)
        bridge = TensorBridge(
            env,
            f"{backend}/{task}",
            rgb=rgb,
            app=app,
            autoreset=True,
            unbounded_limit=unbounded_limit,
        )
        # Only the app created in this call transfers to the bridge.
        bridge._cleanup = owned.pop_all()
        return bridge
