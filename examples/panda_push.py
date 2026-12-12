"""Push a brick with a Panda arm and inspect finger contacts in the replay."""

import argparse
from pathlib import Path

from robochord import Action, Agent, Observation, Request, Stepwise
from robochord.envs.scene import SceneEnv

SCENE = {
    "stage": "workbench",
    "robot": "panda",
    "camera": "overview",
    "objects": [{"name": "block", "asset": "brick", "xy": [0.015, 0.0]}],
    "task": {"type": "push", "targets": {"block": [0.18, 0.0]}},
}

# Position targets for joints 2, 4 and 6 (radians), computed offline for this mount.
# Descend to the left of the brick, then slide the fingertips along +X. Each
# waypoint lasts 0.25 s. SceneEnv interpolates the actuator targets at each step.
APPROACH = [
    (-0.1055, -2.2840, 0.6727),
    (-0.2414, -2.5281, 0.7739),
    (-0.3358, -2.7517, 0.8967),
    (-0.3123, -2.8897, 1.0546),
    (-0.1450, -2.9006, 1.2332),
    (-0.0011, -2.8923, 1.3690),
    (0.0627, -2.8843, 1.4250),
]
PUSH = [
    (0.0951, -2.8234, 1.3986),
    (0.1275, -2.7618, 1.3716),
    (0.1600, -2.6994, 1.3440),
    (0.1928, -2.6361, 1.3158),
    (0.2260, -2.5718, 1.2868),
    (0.2596, -2.5064, 1.2573),
    (0.2938, -2.4397, 1.2270),
    (0.3287, -2.3716, 1.1959),
    (0.3643, -2.3018, 1.1640),
    (0.4008, -2.2302, 1.1311),
    (0.4195, -2.1937, 1.1143),
]
PATH = APPROACH + [APPROACH[-1]] + PUSH


class PandaPush(SceneEnv):
    def _observe(self) -> Observation:
        obs = super()._observe()
        # Sample the contact pairs at each recorded frame.
        obs.state["finger_contact"] = any(
            {self.model.body(i).name for i in self.model.geom_bodyid[pair.geom]}
            in ({"block", "panda0_leftfinger"}, {"block", "panda0_rightfinger"})
            for pair in self.data.contact
        )
        return obs


class Waypoints:
    def propose(self, request: Request) -> list[Action]:
        step = min(len(request.turn.history), len(PATH) - 1)
        j2, j4, j6 = PATH[step]
        # Keep the remaining arm joints at zero and each finger 8 mm from center.
        targets = [0, j2, 0, j4, 0, j6, 0, 0.008, 0.008]
        ranges = request.turn.observation.state["ranges"]
        values = [
            2 * (value - lo) / (hi - lo) - 1
            for value, (lo, hi) in zip(targets, ranges, strict=True)
        ]
        return [Action("control", {"values": values})]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/panda-push"))
    parser.add_argument("--rgb", action="store_true")
    args = parser.parse_args()
    env = PandaPush(SCENE, rgb=args.rgb)
    with Agent(Waypoints(), Stepwise(), env) as agent:
        episode = agent.run(env.task, seed=7, max_steps=len(PATH) + 4)
    episode.save(args.out / "seed-7.json", images=args.rgb)
    episode.report(args.out / "seed-7.html")
    print(episode.stop, len(episode.steps), "steps", args.out / "seed-7.html")
    if not episode.success:
        raise SystemExit(1)
