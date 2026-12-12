"""Run an OpenPI interface fixture in FetchReach or an offline SmolVLA checkpoint probe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from robochord import Agent, Chunked, Observation, Request, Tool, Turn
from robochord.envs import GymRobot
from robochord.models.vla import make_vla


def encode(request: Request) -> dict[str, Any]:
    state = request.turn.observation.state
    return {"hand": state["gripper_xyz"], "goal": state["desired_goal"]}


class ReachFixture:
    """Emit two Cartesian deltas in meters in the shape returned by infer()."""

    def infer(self, inputs: dict[str, Any]) -> dict[str, Any]:
        delta = [
            target - current
            for target, current in zip(inputs["goal"], inputs["hand"], strict=True)
        ]
        move = [min(0.05, max(-0.05, d / 2)) for d in delta]
        return {"actions": [move, move]}


def fetch_controls(delta: list[float], request: Request) -> list[float]:
    # One unit in Fetch corresponds to 5 cm. The final command holds the gripper fixed.
    return [*(d / 0.05 for d in delta), 0.0]


def probe_smolvla(snapshot: Path, processor: Path, seed: int) -> None:
    """Run offline CPU inference on the SmolVLA base input shapes, outside simulation."""
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla import processor_smolvla  # noqa: F401
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    torch.set_num_threads(3)
    torch.manual_seed(seed)
    config = PreTrainedConfig.from_pretrained(str(snapshot))
    config.device = "cpu"
    config.vlm_model_name = str(processor.resolve())
    # The complete policy already contains the backbone parameters.
    config.load_vlm_weights = False
    pre, post = make_pre_post_processors(
        config,
        pretrained_path=str(snapshot),
        preprocessor_overrides={
            "device_processor": {"device": "cpu"},
            "tokenizer_processor": {"tokenizer_name": config.vlm_model_name},
        },
    )
    policy = SmolVLAPolicy.from_pretrained(str(snapshot), config=config, strict=True)
    policy.eval()

    def synthetic(request: Request) -> dict[str, Any]:
        return {
            "observation.state": torch.zeros(6),
            **{f"observation.images.camera{i}": torch.zeros(3, 256, 256) for i in (1, 2, 3)},
        }

    model = make_vla("smolvla", policy, encode=synthetic, preprocessor=pre, postprocessor=post)
    tool = Tool("control", "Inspect the output only", {})
    turn = Turn("Pick up the cube.", Observation({}), (tool,), (), 50)
    with torch.inference_mode():
        actions = model.propose(Request(turn, max_actions=50))
    if len(actions) != 50 or any(len(a.arguments["values"]) != 6 for a in actions):
        raise SystemExit("Expected a 50 x 6 SmolVLA base action chunk")
    print("SmolVLA returned 50 finite 6D actions on synthetic inputs. No simulation was run.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--smolvla", type=Path, help="Local SmolVLA base checkpoint directory")
    parser.add_argument("--processor", type=Path, help="Local SmolVLM2 processor directory")
    args = parser.parse_args()
    if args.smolvla or args.processor:
        if not (args.smolvla and args.processor) or args.report:
            parser.error("Pass both --smolvla and --processor without --report")
        if not (args.smolvla.is_dir() and args.processor.is_dir()):
            parser.error("Both inputs must be local snapshot directories")
        probe_smolvla(args.smolvla, args.processor, args.seed)
        return
    model = make_vla(
        "openpi",
        ReachFixture(),
        encode=encode,
        map_action=fetch_controls,
        label="ReachFixture (no weights)",
    )
    env = GymRobot("reach")
    with Agent(model, Chunked(2), env) as agent:
        episode = agent.run(env.task, seed=args.seed)
    print(json.dumps(episode.summary(), indent=2))
    if args.report:
        episode.report(args.report)
    if not episode.success:
        raise SystemExit("The interface check did not reach the goal")


if __name__ == "__main__":
    main()
