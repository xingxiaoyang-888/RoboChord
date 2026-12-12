"""A CPU-only Panda reaching task with one isolated Bullet client per instance."""

from __future__ import annotations

import io
import math
from random import Random
from typing import Any

from ..contracts import Action, Observation, Tool, Transition
from ..validation import ActionSpace, positive


class PandaReach:
    label = "PandaReach-v0"
    task = "Move the gripper to the center of the red sphere."
    tools = (
        Tool(
            "control",
            "World xyz delta in 5 cm units. Last value opens (+1) or closes (-1) the fingers.",
            {
                "type": "object",
                "properties": {
                    "values": {
                        "type": "array",
                        "minItems": 4,
                        "maxItems": 4,
                        "items": {"type": "number", "minimum": -1, "maximum": 1},
                    }
                },
                "required": ["values"],
                "additionalProperties": False,
            },
        ),
    )

    def __init__(self, *, rgb: bool = False) -> None:
        try:
            import pybullet as pb
            import pybullet_data
        except ImportError as exc:
            raise ImportError("Install the bullet extra for PandaReach") from exc
        self._pb = pb
        self._data = pybullet_data.getDataPath()
        self._space = ActionSpace(self.tools)
        self._rgb = rgb
        self._client = pb.connect(pb.DIRECT)
        if self._client < 0:
            raise RuntimeError("Cannot connect to PyBullet in DIRECT mode")
        self._ready = False

    def _call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        if self._client < 0:
            raise RuntimeError("PandaReach is closed")
        return getattr(self._pb, method)(*args, physicsClientId=self._client, **kwargs)

    def reset(self, *, seed: int) -> Observation:
        positive(seed, "seed", allow_zero=True)
        rng = Random(seed)
        self._ready = False
        self._call("resetSimulation")
        self._call("setAdditionalSearchPath", self._data)
        self._call("setGravity", 0, 0, -9.81)
        self._call("setTimeStep", 1 / 240)
        self._call("loadURDF", "plane.urdf")
        self._arm = self._call("loadURDF", "franka_panda/panda.urdf", useFixedBase=True)
        for joint, angle in enumerate((0, -0.4, 0, -2.4, 0, 2.0, 0.8)):
            self._call("resetJointState", self._arm, joint, angle)
        self._goal = [rng.uniform(0.36, 0.55), rng.uniform(-0.23, 0.23), rng.uniform(0.12, 0.3)]
        marker = self._call(
            "createVisualShape", self._pb.GEOM_SPHERE, radius=0.03, rgbaColor=[1, 0, 0, 1]
        )
        self._call("createMultiBody", baseVisualShapeIndex=marker, basePosition=self._goal)
        obs = self._observe()
        self._ready = True
        return obs

    def _camera(self) -> bytes:
        from PIL import Image

        view = self._pb.computeViewMatrix([1.3, 0.7, 0.85], [0.3, 0, 0.3], [0, 0, 1])
        projection = self._pb.computeProjectionMatrixFOV(50, 4 / 3, 0.05, 3)
        pixels = self._call(
            "getCameraImage", 384, 288, view, projection, renderer=self._pb.ER_TINY_RENDERER
        )[2]
        buffer = io.BytesIO()
        Image.frombytes("RGBA", (384, 288), bytes(pixels)).convert("RGB").save(
            buffer, "JPEG", quality=90
        )
        return buffer.getvalue()

    def _pose(self) -> list[float]:
        return list(self._call("getLinkState", self._arm, 11, computeForwardKinematics=True)[4])

    def _observe(self) -> Observation:
        xyz = self._pose()
        joints = self._call("getJointStates", self._arm, [0, 1, 2, 3, 4, 5, 6, 9, 10])
        return Observation(
            {
                "environment": self.label,
                "gripper_xyz": xyz,
                "achieved_goal": xyz.copy(),
                "desired_goal": self._goal.copy(),
                "joint_positions": [j[0] for j in joints],
            },
            self._camera() if self._rgb else None,
        )

    def step(self, action: Action) -> Transition:
        if not self._ready:
            raise RuntimeError("Reset PandaReach before stepping")
        self._space.check([action], 1)
        self._ready = False
        vector = action.arguments["values"]
        target = [x + 0.05 * d for x, d in zip(self._pose(), vector[:3], strict=True)]
        solution = self._call(
            "calculateInverseKinematics",
            self._arm,
            11,
            target,
            targetOrientation=self._pb.getQuaternionFromEuler([math.pi, 0, 0]),
            maxNumIterations=80,
            residualThreshold=1e-5,
        )
        self._call(
            "setJointMotorControlArray",
            self._arm,
            list(range(7)) + [9, 10],
            self._pb.POSITION_CONTROL,
            targetPositions=[*solution[:7], *([0.02 * (vector[3] + 1)] * 2)],
        )
        for _ in range(24):
            self._call("stepSimulation")
        obs = self._observe()
        distance = math.dist(obs.state["gripper_xyz"], self._goal)
        self._ready = distance >= 0.025
        return Transition(obs, -distance, terminated=not self._ready, success=not self._ready)

    def close(self) -> None:
        if self._client >= 0:
            self._call("disconnect")
            self._client = -1
            self._ready = False
