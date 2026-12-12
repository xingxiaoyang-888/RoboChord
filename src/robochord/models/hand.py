"""An optional state-based HandReach-v3 example. Requires the sim extra."""

from __future__ import annotations

from pathlib import Path

import gymnasium_robotics
import mujoco
import numpy as np

from ..contracts import Action, Request


class HandReachPolicy:
    """Track fingertip goals with a damped Jacobian and small integral correction.

    This uses the bundled hand kinematics in a separate model. It has no reference
    to the running simulator. The controller is specific to the default HandReach
    joint order, absolute actions and actuator coupling.
    """

    def __init__(self) -> None:
        xml = Path(gymnasium_robotics.__file__).parent / "envs/assets/hand/reach.xml"
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.data = mujoco.MjData(self.model)
        self.sites = [
            self.model.site(f"robot0:S_{name}tip").id for name in ("ff", "mf", "rf", "lf", "th")
        ]
        self.driven = self.model.actuator_trnid[:, 0]
        self.coupling = np.eye(self.model.nq)[:, self.driven]
        # The four non-thumb distal joints flex with the adjacent joint.
        for idx in (4, 7, 10, 14):
            self.coupling[self.driven[idx] + 1, idx] = 1
        self.bias = np.zeros(self.model.nu)

    def propose(self, request: Request) -> list[Action]:
        turn = request.turn
        state = turn.observation.state
        if state.get("environment") != "HandReach-v3":
            raise ValueError("HandReachPolicy requires HandReach-v3")
        if not turn.history:
            self.bias.fill(0.0)
        self.data.qpos[:] = state["observation"][: self.model.nq]
        mujoco.mj_forward(self.model, self.data)
        jacobian = np.zeros((15, self.model.nv))
        for i, site in enumerate(self.sites):
            mujoco.mj_jacSite(self.model, self.data, jacobian[i * 3 : i * 3 + 3], None, site)
        matrix = jacobian @ self.coupling
        error = np.subtract(state["desired_goal"], state["achieved_goal"])
        step = matrix.T @ np.linalg.solve(matrix @ matrix.T + 0.03**2 * np.eye(15), error)
        self.bias = np.clip(self.bias + 0.16 * step, -0.4, 0.4)
        target = self.data.qpos[self.driven] + np.clip(1.45 * step + self.bias, -0.45, 0.45)
        lo, hi = self.model.actuator_ctrlrange.T
        values = np.clip(2 * (target - lo) / (hi - lo) - 1, -1, 1)
        return [Action("control", {"values": values.tolist()})]
