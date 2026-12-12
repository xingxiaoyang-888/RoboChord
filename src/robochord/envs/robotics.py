"""Gymnasium bridge for finite one-dimensional Box actions.

No camera is allocated in state-only mode. All data comes from the public reset/step API.
"""

from __future__ import annotations

import io
from typing import Any

from ..contracts import Action, Observation, Tool, Transition

PRESETS = {
    "reach": ("FetchReach-v4", "Move the gripper to the target position."),
    "pick": ("FetchPickAndPlace-v4", "Move the block to the target with the gripper."),
    "hand": ("HandReach-v3", "Move the Shadow Hand fingertips to the target positions."),
    "humanoid": ("Humanoid-v5", "Walk forward while remaining upright."),
}


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


class GymRobot:
    """Select a preset or supply another compatible, registered Gymnasium ID."""

    def __init__(self, name: str, *, rgb: bool = False, **kwargs: Any) -> None:
        try:
            import gymnasium as gym
            import gymnasium_robotics
            import numpy as np
        except ImportError as exc:
            raise ImportError("Install robochord[sim] to use GymRobot") from exc

        gym.register_envs(gymnasium_robotics)
        self.label, self.task = PRESETS.get(name, (name, f"Run the {name} environment."))
        self.rgb = rgb
        self._env = gym.make(self.label, render_mode="rgb_array" if rgb else None, **kwargs)
        space = self._env.action_space
        if (
            not isinstance(space, gym.spaces.Box)
            or len(space.shape) != 1
            or not np.issubdtype(space.dtype, np.floating)
            or not np.isfinite(space.low).all()
            or not np.isfinite(space.high).all()
        ):
            self.close()
            raise ValueError("GymRobot needs a finite, one-dimensional floating point Box")
        self.dim = int(space.shape[0])
        bounds = [
            {"type": "number", "minimum": float(lo), "maximum": float(hi)}
            for lo, hi in zip(space.low, space.high, strict=True)
        ]
        hint = "Use one native action vector in actuator order."
        if self.label.startswith("Fetch"):
            hint = "Send [dx, dy, dz, grip]. XYZ scales by 0.05 m. Grip -1 closes, +1 opens."
        self.tools = (
            Tool(
                "control",
                hint,
                {
                    "type": "object",
                    "properties": {
                        "values": {
                            "type": "array",
                            "minItems": self.dim,
                            "maxItems": self.dim,
                            **(
                                {"items": bounds[0]}
                                if all(b == bounds[0] for b in bounds)
                                else {"prefixItems": bounds, "items": False}
                            ),
                        }
                    },
                    "additionalProperties": False,
                    "required": ["values"],
                },
            ),
        )

    def _observe(self, raw: Any) -> Observation:
        obs = _plain(raw)
        state = obs if isinstance(obs, dict) else {"observation": obs}
        state["environment"] = self.label
        if self.label.startswith("Fetch"):
            state["gripper_xyz"] = state["observation"][:3]
        if self.label.startswith("FetchPickAndPlace"):
            state["block_xyz"] = state["observation"][3:6]
            state["fingers"] = state["observation"][9:11]

        image = None
        if self.rgb:
            import numpy as np
            from PIL import Image

            frame = self._env.render()
            if not isinstance(frame, np.ndarray) or frame.ndim != 3:
                raise ValueError("Expected an RGB array from the simulator")

            with io.BytesIO() as buffer:
                Image.fromarray(frame).save(buffer, format="JPEG", quality=89)
                image = buffer.getvalue()
        return Observation(state, image)

    def reset(self, *, seed: int) -> Observation:
        raw, _ = self._env.reset(seed=seed)
        return self._observe(raw)

    def step(self, action: Action) -> Transition:
        import numpy as np

        values = np.asarray(action.arguments["values"], dtype=self._env.action_space.dtype)
        raw, reward, terminated, truncated, info = self._env.step(values)
        success = bool(info["is_success"]) if "is_success" in info else None
        return Transition(
            self._observe(raw), float(reward), bool(terminated), bool(truncated), success
        )

    def close(self) -> None:
        self._env.close()
