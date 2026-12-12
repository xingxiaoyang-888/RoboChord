"""Use the same absolute-target policy on a MuJoCo Fetch and a PyBullet Panda."""

from __future__ import annotations

import argparse
from pathlib import Path

from robochord import Agent, EmbodiedEnv, Environment, ReachEmbodiment, ReachPolicy, Stepwise
from robochord.envs import GymRobot, PandaReach


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["mujoco", "pybullet", "both"], default="mujoco")
    parser.add_argument("--out", type=Path, default=Path("runs/body"))
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--rgb", action="store_true")
    args = parser.parse_args()

    # Both components are stateless. Keep them fixed across simulators.
    policy, harness = ReachPolicy(), Stepwise()
    backends = ("mujoco", "pybullet") if args.backend == "both" else (args.backend,)
    for backend in backends:
        native: Environment
        if backend == "mujoco":
            native = GymRobot("reach", rgb=args.rgb)
        else:
            native = PandaReach(rgb=args.rgb)
        env = EmbodiedEnv(native, ReachEmbodiment(gain=0.3))
        with Agent(policy, harness, env) as agent:
            run = agent.run("Reach the target", seed=args.seed, max_steps=50)
        run.save(args.out / f"{backend}.json", images=True)
        run.report(args.out / f"{backend}.html")
        print(run.environment)
        for i, step in enumerate(run.steps[:3]):
            print(f"  {i}  {step.action}  ->  {step.native_action}")


if __name__ == "__main__":
    main()
