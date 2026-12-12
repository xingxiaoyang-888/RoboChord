"""Gymnasium bridge for finite one-dimensional Box actions and optional RGB capture."""

from __future__ import annotations

import io
import math
from collections.abc import Mapping
from typing import Any

from ..contracts import Action, ContractError, Observation, Tool, Transition
from ..validation import ActionSpace

PRESETS = {
    "reach": ("FetchReach-v4", "Move the gripper to the target position."),
    "pick": ("FetchPickAndPlace-v4", "Move the block to the target with the gripper."),
    "hand": ("HandReach-v3", "Move the Shadow Hand fingertips to the target positions."),
    "humanoid": ("Humanoid-v5", "Walk forward while remaining upright."),
}

_FETCH = {"FetchReach-v4", "FetchPickAndPlace-v4", "FetchSlide-v4", "FetchPush-v4"}
_HINTS = {
    "FetchPickAndPlace-v4": (
        "Send [dx, dy, dz, grip]. XYZ scales by 0.05 m. Grip -1 closes, +1 opens."
    ),
    "HandReach-v3": (
        "Send 20 normalized position commands in wrist (2), index (3), middle (3), "
        "ring (3), little (4), thumb (5) order. Fingertip goals use the same finger order."
    ),
    "Humanoid-v5": (
        "Send 17 motor commands in abdomen (3), right leg (4), left leg (4), "
        "right arm (3), left arm (3) order."
    ),
}


def _plain(value: Any) -> Any:
    """Detach nested Gymnasium buffers and preserve JSON types, including NumPy scalars."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise ContractError("Observation keys must be strings")
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ContractError("Expected finite JSON values in simulator data")


def _controls(space: Any, label: str) -> tuple[int, Tool]:
    import gymnasium as gym
    import numpy as np

    if (
        not isinstance(space, gym.spaces.Box)
        or len(space.shape) != 1
        or not space.shape[0]
        or not np.issubdtype(space.dtype, np.floating)
        or not np.isfinite(space.low).all()
        or not np.isfinite(space.high).all()
    ):
        raise ValueError("GymRobot needs a non-empty, finite, one-dimensional floating point Box")

    dim = int(space.shape[0])
    bounds = [
        {"type": "number", "minimum": float(lo), "maximum": float(hi)}
        for lo, hi in zip(space.low, space.high, strict=True)
    ]
    items = (
        {"items": bounds[0]}
        if all(b == bounds[0] for b in bounds)
        else {"prefixItems": bounds, "items": False}
    )
    hint = _HINTS.get(label, f"Send {dim} native control values in actuator order.")
    if label in _FETCH and label != "FetchPickAndPlace-v4":
        hint = "Send [dx, dy, dz, 0]. XYZ scales by 0.05 m. The gripper is fixed."
    return dim, Tool(
        "control",
        hint,
        {
            "type": "object",
            "properties": {"values": {"type": "array", "minItems": dim, "maxItems": dim, **items}},
            "additionalProperties": False,
            "required": ["values"],
        },
    )


class GymRobot:
    """Select a preset or supply another compatible, registered Gymnasium ID."""

    def __init__(self, name: str, *, rgb: bool = False, **kwargs: Any) -> None:
        try:
            import gymnasium as gym
            import gymnasium_robotics
        except ImportError as exc:
            raise ImportError("Install robochord[sim] to use GymRobot") from exc

        if "render_mode" in kwargs:
            raise ValueError("GymRobot manages render_mode. Use rgb=True for camera observations.")
        gym.register_envs(gymnasium_robotics)
        self.label, self.task = PRESETS.get(name, (name, f"Run the {name} environment."))
        self._family = self.label.replace("Dense-", "-")
        self.rgb = rgb
        self._env = gym.make(self.label, render_mode="rgb_array" if rgb else None, **kwargs)
        self._closed = False
        try:
            self.dim, control = _controls(self._env.action_space, self._family)
            self.tools = (control,)
            self._controls = ActionSpace(self.tools)
        except Exception:
            self.close()
            raise

    def _render(self, state: dict[str, Any]) -> Any:
        if self._family not in _FETCH and self._family != "HandReach-v3":
            return self._env.render()

        # Gymnasium Robotics' goal overlay calls mj_forward, updating cached body poses
        # that Fetch reads for the next mocap command. Paint just the visual sites at
        # the observed world coordinates and leave all physics and model data intact.
        import numpy as np

        base: Any = self._env.unwrapped
        markers = {"target": state["desired_goal"]}
        if self._family == "HandReach-v3":
            markers["finger"] = state["achieved_goal"]
        sites = base.data.site_xpos
        original = sites.copy()
        try:
            for prefix, positions in markers.items():
                for index, xyz in enumerate(np.asarray(positions).reshape(-1, 3)):
                    sites[base.model.site(f"{prefix}{index}").id] = xyz
            return base.mujoco_renderer.render("rgb_array")
        finally:
            sites[:] = original

    def _observe(self, raw: Any) -> Observation:
        obs = _plain(raw)
        state = obs if isinstance(obs, dict) else {"observation": obs}
        state.setdefault("environment", self.label)
        if self._family in _FETCH:
            state["gripper_xyz"] = state["observation"][:3]
        if self._family == "FetchPickAndPlace-v4":
            state["block_xyz"] = state["observation"][3:6]
            state["fingers"] = state["observation"][9:11]

        image = None
        if self.rgb:
            import numpy as np
            from PIL import Image

            try:
                frame = self._render(state)
            except Exception as exc:
                raise ValueError(
                    f"RGB capture failed for {self.label}. Check the renderer and OpenGL "
                    "context, or run without --rgb."
                ) from exc
            if (
                not isinstance(frame, np.ndarray)
                or frame.dtype != np.uint8
                or frame.ndim != 3
                or frame.shape[2] != 3
                or not frame.size
            ):
                raise ContractError("Expected a non-empty uint8 RGB array of shape (H, W, 3)")

            with io.BytesIO() as buffer:
                Image.fromarray(frame).save(buffer, format="JPEG", quality=89)
                image = buffer.getvalue()
        return Observation(state, image)

    def reset(self, *, seed: int) -> Observation:
        if self._closed:
            raise RuntimeError("Cannot reset a closed GymRobot")
        raw, _ = self._env.reset(seed=seed)
        return self._observe(raw)

    def step(self, action: Action) -> Transition:
        import numpy as np

        if self._closed:
            raise RuntimeError("Cannot step a closed GymRobot")
        self._controls.check([action], 1)
        values = np.asarray(action.arguments["values"], dtype=self._env.action_space.dtype)
        raw, reward, terminated, truncated, info = self._env.step(values)
        status = _plain(info.get("is_success"))
        if status is not None and status not in (0, 1):
            raise ContractError("is_success must be a boolean, 0, 1, or null")
        success = None if status is None else bool(status)
        if not math.isfinite(reward):
            raise ContractError("Non-finite simulator reward")
        return Transition(
            self._observe(raw), float(reward), bool(terminated), bool(truncated), success
        )

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._env.close()
