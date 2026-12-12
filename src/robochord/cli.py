"""Run one episode locally. Network access requires an explicit chat endpoint."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from . import Agent, Chunked, Harness, JsonHarness, Model, Stepwise
from .envs import GymRobot, Tabletop
from .envs.robotics import PRESETS
from .models import ChatModel, DemoPolicy, TextChatModel, ZeroPolicy


def _positive(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="robochord", description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    run = subs.add_parser("run", help="Run an episode and print a JSON summary")
    run.add_argument("env", choices=["tabletop", *PRESETS], nargs="?", default="tabletop")
    run.add_argument(
        "--model",
        choices=["demo", "zero", "chat", "text"],
        help="Default is demo, except humanoid (zero). Chat uses tools and text uses JSON.",
    )
    run.add_argument("--chat-model", help="Model ID served by the selected endpoint")
    run.add_argument("--base-url", help="Chat API URL, typically ending in /v1")
    run.add_argument(
        "--task", help="Instruction for the model. Does not change the simulator goal."
    )
    run.add_argument("--chunk", type=_positive, default=1, help="Replan every N actions at most")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--steps", type=_positive, help="Step budget (50, or 10 for zero policy)")
    run.add_argument("--rgb", action="store_true", help="Render JPEG observations in MuJoCo")
    run.add_argument("--trace", type=Path, help="Save state and action history to JSON")
    run.add_argument(
        "--report", type=Path, help="Write an interactive HTML replay, including images"
    )
    args = parser.parse_args(argv)
    kind = args.model or ("zero" if args.env == "humanoid" else "demo")
    model: Model
    if kind in ("chat", "text"):
        if not args.base_url or not args.chat_model:
            parser.error("Chat endpoints require --base-url and --chat-model")
        if kind == "text" and args.chunk != 1:
            parser.error("The text harness requests one action at a time")
        endpoint = ChatModel if kind == "chat" else TextChatModel
        model = endpoint(
            args.chat_model, base_url=args.base_url, api_key=os.environ.get("ROBOCHORD_API_KEY")
        )
    elif kind == "zero":
        if args.env == "tabletop":
            parser.error("The zero control policy requires a physics environment")
        model = ZeroPolicy()
    elif args.env == "hand":
        try:
            from .models.hand import HandReachPolicy
        except ImportError:
            parser.error("Install robochord[sim] for Shadow Hand")
        model = HandReachPolicy()
    else:
        if args.env == "humanoid":
            parser.error(
                "The humanoid preset provides a zero-control smoke test. Use --model zero"
            )
        model = DemoPolicy()
    if args.rgb and args.env == "tabletop":
        parser.error("Tabletop is symbolic and does not provide camera frames")
    if args.trace and args.report and args.trace.resolve() == args.report.resolve():
        parser.error("Trace and report need different output paths")
    if args.seed < 0:
        parser.error("Seed must be non-negative")
    harness: Harness = Stepwise() if args.chunk == 1 else Chunked(args.chunk)
    if kind == "text":
        harness = JsonHarness()
    try:
        env = Tabletop() if args.env == "tabletop" else GymRobot(args.env, rgb=args.rgb)
        with Agent(model, harness, env) as agent:
            episode = agent.run(
                args.task or env.task,
                seed=args.seed,
                max_steps=args.steps or (10 if kind == "zero" else 50),
            )
        if args.trace:
            episode.save(args.trace)
        if args.report:
            episode.report(args.report)
    except (ValueError, ImportError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(episode.summary(), ensure_ascii=False, allow_nan=False, indent=2))
    return 0
