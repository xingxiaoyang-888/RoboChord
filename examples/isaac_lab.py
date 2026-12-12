"""Run a short, simulation-only zero-action check inside an Isaac Lab environment."""

from __future__ import annotations

import argparse
from pathlib import Path

from robochord import Agent, Stepwise
from robochord.envs.bridge import make_bridge
from robochord.models import ZeroPolicy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="Isaac-Reach-Franka-v0")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rgb", action="store_true")
    parser.add_argument("--seed", default=7, type=int)
    parser.add_argument("--steps", default=5, type=int)
    parser.add_argument("--out", type=Path, default=Path("runs/isaac.json"))
    args = parser.parse_args()
    if args.steps < 1 or args.seed < 0:
        parser.error("Use a positive step count and a non-negative seed")
    env = make_bridge("isaaclab", args.task, device=args.device, rgb=args.rgb)
    with Agent(ZeroPolicy(), Stepwise(), env) as agent:
        try:
            episode = agent.run(env.task, seed=args.seed, max_steps=args.steps)
            print(episode.summary())
        finally:
            if agent.last_episode is not None:
                agent.last_episode.save(args.out, images=args.rgb)


if __name__ == "__main__":
    main()
