"""An asset scene as a native RoboChord Environment with normalized position commands."""

from __future__ import annotations

import io
import math
from copy import deepcopy

from ..assets.robots import TABLETOP_ROBOTS, reset_robot
from ..assets.scenes import dimensions, scene_spec, scene_xml
from ..contracts import Action, Observation, State, Tool, Transition
from ..validation import ActionSpace

CONTROL_HZ = 4


class SceneEnv:
    """Each command interpolates actuator setpoints over a quarter second of physics."""

    def __init__(self, scene: str | State, *, rgb: bool = False):
        import mujoco as mj

        self.spec = spec = scene_spec(scene, require_task=True)
        self.goal = spec["task"]
        self.robot = spec.get("robot", "none")
        self.label = f"MuJoCo/{spec['stage']}/{self.robot}/{self.goal['type']}"
        self.task = self._instruction()
        self.sizes = {o["name"]: dimensions(o["asset"]) for o in spec.get("objects", [])}
        self.fixtures = [o["name"] for o in spec.get("fixtures", [])]
        self.model = m = mj.MjModel.from_xml_string(scene_xml(spec))
        self.data = mj.MjData(m)
        if not m.nu or not m.actuator_ctrllimited.all():
            raise ValueError("A scene needs bounded actuators")
        self.channels = [m.actuator(i).name or f"channel_{i}" for i in range(m.nu)]
        self.body_names = [m.body(i).name or f"body_{i}" for i in range(m.nbody)]
        self.lo = m.actuator_ctrlrange[:, 0]
        self.width = m.actuator_ctrlrange[:, 1] - self.lo
        self.tools = (
            Tool(
                "control",
                "Set normalized actuator targets in channel order, from -1 (lower limit) to +1 (upper limit).",
                {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["values"],
                    "properties": {
                        "values": {
                            "type": "array",
                            "minItems": m.nu,
                            "maxItems": m.nu,
                            "items": {"type": "number", "minimum": -1, "maximum": 1},
                        }
                    },
                },
            ),
        )
        self.space = ActionSpace(self.tools)
        self.lifted: set[str] = set()
        self.camera = mj.Renderer(m, height=360, width=576) if rgb else None

    def _instruction(self) -> str:
        g = self.goal
        if g["type"] == "actuate":
            return f"Drive {g['fixture']} to {g['fraction']:.0%} of its travel."
        if g["type"] == "stack":
            return f"Stack {g['item']} on {g['support']} and release it."
        return f"{g['type']} at these XY targets in metres: {g['targets']}."

    def _observe(self) -> Observation:
        d = self.data
        state: State = {
            "environment": self.label,
            "task": deepcopy(self.goal),
            "time": float(d.time),
            "channels": self.channels.copy(),
            "ranges": self.model.actuator_ctrlrange.tolist(),
            "targets": d.ctrl.tolist(),
            "qpos": d.qpos.tolist(),
            "qvel": d.qvel.tolist(),
            "contacts": [
                list(pair)
                for pair in sorted(
                    {
                        tuple(self.body_names[i] for i in self.model.geom_bodyid[c.geom])
                        for c in d.contact
                    }
                )
            ],
            "objects": {key: d.body(key).xpos.tolist() for key in self.sizes},
            "sizes": {k: list(v) for k, v in self.sizes.items()},
            "lifted": sorted(self.lifted),
            "fixtures": {
                name: {
                    "position": float(d.joint(name + "_joint").qpos[0]),
                    "handle": d.site(name + "_handle").xpos.tolist(),
                }
                for name in self.fixtures
            },
        }
        if not d.time:
            state["scene"] = deepcopy(self.spec)
        if self.robot == "gantry":
            state["gripper_xyz"] = d.site("tcp").xpos.tolist()
        if self.camera is None:
            return Observation(state)
        from PIL import Image

        self.camera.update_scene(d, camera=self.spec.get("camera", "detail"))
        frame = io.BytesIO()
        Image.fromarray(self.camera.render()).save(frame, "JPEG", quality=91)
        return Observation(state, frame.getvalue())

    def reset(self, *, seed: int) -> Observation:
        import mujoco as mj

        self.lifted.clear()
        if self.robot == "gantry":
            mj.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        else:
            mj.mj_resetData(self.model, self.data)
            if self.robot in TABLETOP_ROBOTS:
                reset_robot(self.model, self.data, self.robot)
        mj.mj_forward(self.model, self.data)
        return self._observe()

    def _supported(self, name: str, support: str | None) -> bool:
        m, d = self.model, self.data
        body = m.body(name).id
        other = m.body(support).id if support else 0
        for c in d.contact:
            if set(m.geom_bodyid[c.geom]) == {body, other}:
                if support or m.geom("table").id in c.geom:
                    return True
        return False

    def _score(self) -> tuple[float, bool]:
        goal, m, d = self.goal, self.model, self.data
        kind = goal["type"]
        if kind == "actuate":
            joint = goal["fixture"] + "_joint"
            error = abs(float(d.joint(joint).qpos[0] / m.joint(joint).range[1]) - goal["fraction"])
            return -error, error < 0.025 and abs(float(d.joint(joint).qvel[0])) < 0.04
        support = goal.get("support")
        goals = goal.get("targets", {})
        if support:
            goals = {goal["item"]: d.body(support).xpos[:2]}
        distance, done = 0.0, True
        for name, xy in goals.items():
            obj = d.body(name)
            z = self.sizes[name][2] / 2
            if support:
                z += float(d.body(support).xpos[2]) + self.sizes[support][2] / 2
            error = math.dist(obj.xpos, (*xy, z))
            distance += error
            raised = name in self.lifted
            done &= (
                error <= (0.006 if kind == "insert" else 0.023)
                and abs(float(obj.xpos[2]) - z) < 0.005
                and (raised if kind != "push" else not raised)
                and self._supported(name, support)
                and math.hypot(*obj.cvel[:3]) < 0.22
                and math.hypot(*obj.cvel[3:]) < 0.02
                and (
                    self.robot != "gantry"
                    or kind == "push"
                    or float(d.site("tcp").xpos[2]) > z + 0.055
                )
            )
        return -distance, bool(done)

    def step(self, action: Action) -> Transition:
        import mujoco as mj
        import numpy as np

        self.space.check([action], 1)
        m, d = self.model, self.data
        start = d.ctrl.copy()
        target = self.lo + (np.asarray(action.arguments["values"]) + 1) * self.width / 2
        # Smooth a setpoint, never write object poses or attach a grasped body.
        steps = round(1 / (CONTROL_HZ * m.opt.timestep))
        ramp = round(steps * 0.8)
        for i in range(1, ramp + 1):
            t = i / ramp
            d.ctrl[:] = start + t * t * (3 - 2 * t) * (target - start)
            mj.mj_step(m, d)
        mj.mj_step(m, d, nstep=steps - ramp)
        mj.mj_forward(m, d)
        for name, size in self.sizes.items():
            if d.body(name).xpos[2] > size[2] / 2 + 0.035:
                self.lifted.add(name)
        reward, success = self._score()
        return Transition(self._observe(), reward, terminated=success, success=success)

    def close(self) -> None:
        if self.camera is not None:
            self.camera.close()
            self.camera = None
