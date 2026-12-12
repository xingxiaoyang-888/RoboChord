"""Push a bundled object into a target with a single-axis MuJoCo paddle.

Install RoboChord with the sim extra and run with --object apple.
Add --rgb for camera frames in both recordings.
"""

from __future__ import annotations

import argparse
import io
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

from robochord import Action, Agent, Observation, Request, Stepwise, Tool, Transition
from robochord.assets import get_object, list_objects

GOAL_X = 0.20
RADIUS = 0.03


class PushPolicy:
    """Slow down near the target using the latest object position."""

    def propose(self, request: Request) -> list[Action]:
        state = request.turn.observation.state
        gap = state["desired_goal"][0] - state["achieved_goal"][0]
        return [Action("push", {"speed": min(0.15, max(0.0, 2 * gap))})]


class PushScene:
    tools = (
        Tool(
            "push",
            "Command the paddle's speed along +X in metres per second.",
            {
                "type": "object",
                "properties": {"speed": {"type": "number", "minimum": 0, "maximum": 0.15}},
                "required": ["speed"],
                "additionalProperties": False,
            },
        ),
    )

    def __init__(self, name: str, *, rgb: bool = False):
        obj = get_object(name)
        self.name = obj.name
        scene = ET.fromstring(obj.mjcf)
        world = scene.find("worldbody")
        # Leave a 3 cm gap and use a face tall enough to catch rounded sides.
        width, _, height = obj.size
        x = -width / 2 - 0.04
        half_height = min(0.2 * width, height / 2)
        additions = ET.fromstring(f"""
          <worldbody>
            <body name="paddle" pos="{x} 0 {half_height + 0.001}">
              <joint name="slide" type="slide" axis="1 0 0"/>
              <geom type="box" size="0.01 0.055 {half_height}" rgba=".10 .33 .76 1"
                    mass="0.4" priority="1" solref=".005 1"/>
            </body>
            <site type="cylinder" pos="{GOAL_X} 0 .0003" size="{RADIUS} .0002"
                  rgba="0 .68 .42 .75"/>
            <camera name="overview" pos=".08 -.45 .52" xyaxes="1 0 0 0 .48 .45" fovy="28"/>
          </worldbody>
        """)
        world.extend(additions)
        actuator = ET.SubElement(scene, "actuator")
        ET.SubElement(actuator, "velocity", joint="slide", kv="120", ctrlrange="0 .15")
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.pair = {self.model.body(body).id for body in ("object", "paddle")}
        self.camera = mujoco.Renderer(self.model, width=560, height=336) if rgb else None

    def observe(self, contact: bool = False) -> Observation:
        mujoco.mj_forward(self.model, self.data)
        state = {
            "object": self.name,
            "achieved_goal": self.data.body("object").xpos[:2].tolist(),
            "desired_goal": [GOAL_X, 0],
            "paddle_x": float(self.data.body("paddle").xpos[0]),
            "contact": contact,
        }
        if self.camera is None:
            return Observation(state)
        from PIL import Image

        self.camera.update_scene(self.data, camera="overview")
        frame = io.BytesIO()
        Image.fromarray(self.camera.render()).save(frame, "JPEG", quality=90)
        return Observation(state, frame.getvalue())

    def reset(self, *, seed: int) -> Observation:
        mujoco.mj_resetData(self.model, self.data)
        return self.observe()

    def step(self, action: Action) -> Transition:
        # Only the paddle is actuated. Contact forces move the free body.
        self.data.ctrl[0] = action.arguments["speed"]
        contact = False
        for _ in range(round(0.1 / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)
            # Count even a brief touch between two 10 Hz observations.
            contact = contact or any(
                set(self.model.geom_bodyid[c.geom]) == self.pair for c in self.data.contact
            )
        obs = self.observe(contact)
        distance = math.dist(obs.state["achieved_goal"], obs.state["desired_goal"])
        reached = distance <= RADIUS
        return Transition(obs, -distance, terminated=reached, success=reached)

    def close(self) -> None:
        if self.camera is not None:
            self.camera.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object", choices=[obj.name for obj in list_objects()], default="apple")
    parser.add_argument("--rgb", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("runs/push"))
    args = parser.parse_args()
    scene = PushScene(args.object, rgb=args.rgb)
    with Agent(PushPolicy(), Stepwise(), scene) as agent:
        episode = agent.run(f"Push the center of the {scene.name} into the green disk.", seed=7)
    episode.save(args.out / "seed-7.json", images=args.rgb)
    episode.report(args.out / "seed-7.html")
    print(scene.name, episode.stop, len(episode.steps), "steps", args.out / "seed-7.html")
    if not episode.success:
        raise SystemExit(1)
