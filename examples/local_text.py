"""Rank available Tabletop skills with a small local text model on CPU.

See docs/chat.md for setup. This example uses the language model to choose a
color. The harness implements pick/place. No simulator or HTTP server is needed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from robochord import Action, Agent, Request, Skill, SkillHarness, Stepwise, Tool, Turn
from robochord.envs import Tabletop
from robochord.envs.tabletop import COLORS

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"


class RankColors:
    """Score one candidate completion per available color and return the best one."""

    def __init__(self, model_dir: Path | None) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.label = MODEL_ID if model_dir is None else "local-text"
        source = MODEL_ID if model_dir is None else str(model_dir)
        options = {
            "local_files_only": model_dir is not None,
            "revision": REVISION if model_dir is None else None,
            "token": False,
            "trust_remote_code": False,
        }
        self.tokenizer = AutoTokenizer.from_pretrained(source, **options)
        self.model = AutoModelForCausalLM.from_pretrained(
            source, use_safetensors=True, torch_dtype=torch.float32, **options
        ).eval()

    def propose(self, request: Request) -> list[Action]:
        import torch

        turn = request.turn
        available = turn.observation.state["blocks"]
        choices = [t.name for t in turn.tools if t.name in available]
        messages = [
            {"role": "system", "content": "Choose the next block. Reply with one color."},
            {"role": "user", "content": f"{turn.task} Available colors: {', '.join(choices)}."},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        )
        scores = {}
        with torch.inference_mode():
            for color in choices:
                suffix = self.tokenizer.encode(
                    color, add_special_tokens=False, return_tensors="pt"
                )
                tokens = torch.cat((prompt, suffix), dim=1)
                labels = tokens.clone()
                # Only the candidate tokens contribute to the mean negative log-likelihood.
                labels[:, : prompt.shape[1]] = -100
                scores[color] = self.model(tokens, labels=labels, use_cache=False).loss.item()
        choice = min(scores, key=scores.__getitem__)
        print(f"Selected {choice} (mean token loss {scores[choice]:.3f})")
        return [Action(choice)]


def sort_color(turn: Turn, selection: Action) -> list[Action]:
    color = selection.name
    return [Action("pick", {"block": color}), Action("place", {"bin": color})]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--download", action="store_true", help="Fetch the pinned public checkpoint"
    )
    source.add_argument("--model-dir", type=Path, help="Use an existing local snapshot offline")
    parser.add_argument("--report", type=Path, help="Save an offline HTML replay")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.model_dir is not None and not args.model_dir.is_dir():
        parser.error("--model-dir must point to a local checkpoint directory")
    try:
        import torch

        torch.set_num_threads(min(4, torch.get_num_threads()))
        model = RankColors(args.model_dir)
    except ImportError:
        parser.error("Install CPU PyTorch and Transformers as described in docs/chat.md")
    except (OSError, ValueError):
        parser.error("Cannot load the checkpoint. Check its files or the download connection")
    skills = [
        Skill(
            Tool(
                color,
                f"Sort the {color} block",
                {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            ),
            sort_color,
        )
        for color in COLORS
    ]
    with Agent(model, SkillHarness(Stepwise(), skills), Tabletop()) as agent:
        run = agent.run(Tabletop.task, seed=args.seed, max_calls=3, max_steps=6)
    print(json.dumps(run.summary(), indent=2))
    if args.report:
        run.report(args.report)
    if not run.success:
        raise SystemExit("The sorting task did not finish")


if __name__ == "__main__":
    main()
