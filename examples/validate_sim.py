"""Reproduce the offline simulation checks with fresh episodes and a fixed seed set."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from statistics import mean

from robochord import Agent, Chunked, Stepwise
from robochord.envs import GymRobot
from robochord.models import DemoPolicy, ZeroPolicy
from robochord.models.hand import HandReachPolicy


def validate(count: int) -> dict:
    rows = []
    for name, policy, harness in [
        ("reach", DemoPolicy, Stepwise()),
        ("reach", DemoPolicy, Chunked(4)),
        ("pick", DemoPolicy, Stepwise()),
        ("pick", DemoPolicy, Chunked(4)),
        ("hand", HandReachPolicy, Stepwise()),
        ("humanoid", ZeroPolicy, Stepwise()),
    ]:
        episodes = []
        for seed in range(count):
            env = GymRobot(name)
            with Agent(policy(), harness, env) as agent:
                ep = agent.run(env.task, seed=seed, max_steps=10 if name == "humanoid" else 50)
            episodes.append(
                {
                    "seed": seed,
                    "success": ep.success,
                    "stop": ep.stop,
                    "steps": len(ep.steps),
                    "calls": ep.model_calls,
                    "reward": ep.total_reward,
                }
            )
        successes = [e["success"] for e in episodes if e["success"] is not None]
        row = {
            "env": env.label,
            "policy": ep.model,
            "harness": ep.harness,
            "budget": ep.max_steps,
            "episodes": len(episodes),
            "successes": sum(successes) if successes else None,
            "mean_steps": mean(e["steps"] for e in episodes),
            "mean_calls": mean(e["calls"] for e in episodes),
        }
        print(json.dumps(row), flush=True)
        rows.append({**row, "runs": episodes})
    return {
        "packages": {
            name: version(name) for name in ("gymnasium", "gymnasium-robotics", "mujoco", "numpy")
        },
        "rgb": False,
        "results": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("runs/validation.json"))
    args = parser.parse_args()
    if args.seeds <= 0:
        parser.error("Number of seeds must be positive")
    results = validate(args.seeds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
