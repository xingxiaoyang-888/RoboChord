"""Run, compare and inspect robot-use agents in simulation."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from functools import cache, partial
from importlib.metadata import version
from pathlib import Path
from typing import Any

from . import Agent, Chunked, Episode, Harness, JsonHarness, Model, Stepwise, compare
from .envs import GymRobot, Tabletop
from .envs.robotics import PRESETS
from .evaluation import BUILTIN_METRICS, evaluate, summarize_metrics
from .models import DemoPolicy, ZeroPolicy
from .models.providers import PROVIDERS, make_chat
from .workflow import load_workflow, run_workflow


def _positive(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def _natural(text: str) -> int:
    n = int(text)
    if n < 0:
        raise argparse.ArgumentTypeError("expected a non-negative integer")
    return n


def _env_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("env", choices=["tabletop", *PRESETS], nargs="?", default="tabletop")


def _common(parser: argparse.ArgumentParser) -> None:
    _env_arg(parser)
    parser.add_argument(
        "--model",
        choices=["demo", "zero", "chat", "text"],
        help="Offline demo by default, zero for humanoid. Chat uses native tools. Text uses JSON.",
    )
    parser.add_argument(
        "--provider", choices=PROVIDERS, help="HTTP protocol for chat/text (default openai)"
    )
    parser.add_argument("--chat-model", help="Model ID served by the chat endpoint")
    parser.add_argument("--base-url", help="Chat API prefix, typically ending in /v1")
    parser.add_argument("--timeout", type=float, help="Chat HTTP timeout in seconds (default 45)")
    parser.add_argument("--task", help="Model instruction. The simulator goal is unchanged.")
    parser.add_argument(
        "--steps",
        type=_positive,
        help="Environment step budget per episode (default 50, or 10 for zero)",
    )
    parser.add_argument(
        "--max-calls",
        type=_natural,
        help="Cap model requests per episode, including retries by the harness",
    )
    parser.add_argument(
        "--rgb", action="store_true", help="Include camera images with the state in MuJoCo"
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="robochord", description=__doc__)
    parser.add_argument("--version", action="version", version="%(prog)s " + version("robochord"))
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="Create an editable, offline Python and YAML project")
    init.add_argument("directory", type=Path, help="New directory to create")
    share = commands.add_parser("share", help="Prepare or check a workflow contribution offline")
    modes = share.add_subparsers(dest="share_mode", required=True)
    package = modes.add_parser("init", help="Create an editable workflow bundle")
    package.add_argument("workflow", type=Path)
    package.add_argument("directory", type=Path, help="A new or empty folder named after the ID")
    package.add_argument("--title", required=True)
    package.add_argument("--author", required=True)
    package.add_argument("--summary", required=True)
    package.add_argument("--profile", choices=["core", "sim", "external"], required=True)
    package.add_argument("--tag", action="append", required=True, dest="tags")
    package.add_argument("--derived-from", help="Parent workflow ID")
    check = modes.add_parser("check", help="Validate a bundle without executing it")
    check.add_argument("directory", type=Path)
    assets = commands.add_parser("assets", help="List or export the bundled simulation objects")
    assets.add_argument(
        "--library",
        action="store_true",
        help="Include robots, rooms, fixtures, materials and tasks",
    )
    assets.add_argument(
        "--json", action="store_true", help="Print metadata as JSON (size in m, mass in kg)"
    )
    assets.add_argument(
        "--export", type=Path, metavar="DIRECTORY", help="Copy all assets to a new or empty folder"
    )
    workflow = commands.add_parser("workflow", help="Validate or run a YAML experiment")
    workflow.add_argument("config", type=Path)
    workflow.add_argument(
        "--check", action="store_true", help="Check structure without loading models or backends"
    )
    workflow.add_argument(
        "--out", type=Path, help="Empty directory for reports, trace files and summary"
    )
    workflow.add_argument(
        "--vision-dir", type=Path, help="Trusted local Transformers checkpoint for provider vision"
    )
    workflow.add_argument(
        "--auth",
        action="store_true",
        help="Use ROBOCHORD_<PROVIDER>_API_KEY with endpoints in this trusted file",
    )
    run = commands.add_parser("run", help="Run one episode and print the summary as JSON")
    _common(run)
    run.add_argument("--chunk", type=_positive, default=1, help="Replan every N actions at most")
    run.add_argument("--seed", type=_natural, default=0)
    run.add_argument("--trace", type=Path, help="Write a JSON trace (states and actions)")
    run.add_argument(
        "--save-images", action="store_true", help="Include captured JPEGs in the JSON trace"
    )
    run.add_argument(
        "--report", type=Path, help="Write a standalone HTML replay, including available images"
    )
    sweep = commands.add_parser("compare", help="Compare chunk sizes on the same seeds")
    _common(sweep)
    sweep.add_argument("--seeds", type=_natural, nargs="+", default=[0, 1, 2])
    sweep.add_argument(
        "--chunks",
        type=_positive,
        nargs="+",
        default=[1, 4],
        help="First size is the baseline (default 1 4)",
    )
    sweep.add_argument(
        "--out", type=Path, help="Empty directory for comparison.json and individual traces"
    )
    sweep.add_argument("--json", action="store_true", help="Print the complete comparison as JSON")
    score = commands.add_parser("score", help="Compute metrics from saved traces offline")
    score.add_argument("traces", nargs="+", type=Path)
    score.add_argument(
        "--metrics",
        nargs="+",
        choices=tuple(BUILTIN_METRICS),
        default=list(BUILTIN_METRICS),
        help="Default to all built-in metrics",
    )
    replay = commands.add_parser(
        "replay", help="Validate a saved trace and regenerate its offline report"
    )
    replay.add_argument("trace", type=Path)
    replay.add_argument("--report", type=Path, required=True)
    info = commands.add_parser(
        "inspect", help="Show an environment's tools and initial state without a model"
    )
    _env_arg(info)
    info.add_argument("--seed", type=_natural, default=0)
    return parser


def _env(name: str, rgb: bool = False) -> Tabletop | GymRobot:
    return Tabletop() if name == "tabletop" else GymRobot(name, rgb=rgb)


def _agent(args: argparse.Namespace, size: int) -> Agent[Any]:
    model: Model[Any]
    if args.model in ("chat", "text"):
        if not args.base_url or not args.chat_model:
            raise ValueError("Chat endpoints require --base-url and --chat-model")
        if args.model == "text" and size != 1:
            raise ValueError("The text harness requests one action at a time")
        model = make_chat(
            args.provider or "openai",
            args.chat_model,
            base_url=args.base_url,
            mode="tools" if args.model == "chat" else "text",
            timeout=45 if args.timeout is None else args.timeout,
            api_key=os.environ.get("ROBOCHORD_API_KEY"),
        )
    elif args.model == "zero":
        if args.env == "tabletop":
            raise ValueError("The zero control policy requires a physics environment")
        model = ZeroPolicy()
    elif args.env == "hand":
        try:
            from .models.hand import HandReachPolicy
        except ImportError as exc:
            raise ImportError(
                'Install the sim extra with python -m pip install -e ".[sim]"'
            ) from exc
        model = HandReachPolicy()
    else:
        if args.env == "humanoid":
            raise ValueError(
                "The humanoid preset provides a zero-control smoke test. Use --model zero"
            )
        model = DemoPolicy()
    harness: Harness[Any] = Stepwise() if size == 1 else Chunked(size)
    if args.model == "text":
        harness = JsonHarness()
    return Agent(model, harness, _env(args.env, args.rgb))


def _print_json(data: object) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))


def _assets(args: argparse.Namespace) -> None:
    from .assets import export_assets, list_objects
    from .assets.library import export_library, library

    if args.export is not None:
        path = export_library(args.export) if args.library else export_assets(args.export)
        print(f"Exported assets to {path}", file=sys.stderr if args.json else sys.stdout)
        if not args.json:
            return
    if args.library:
        index = library()
        if args.json:
            _print_json(index)
        else:
            for group, entries in index.items():
                print(f"{group.title():<10} {len(entries):>2}  {', '.join(entries)}")
        return
    objects = list_objects()
    if args.json:
        _print_json(
            [
                {"name": obj.name, "size": obj.size, "mass": obj.mass, "collision": obj.collision}
                for obj in objects
            ]
        )
        return
    print(f"{'Name':<18} {'Size (m, X x Y x Z)':<26} {'Mass (kg)':>9}  Collision")
    for obj in objects:
        size = " x ".join(f"{v:g}" for v in obj.size)
        print(f"{obj.name:<18} {size:<26} {obj.mass:9g}  {obj.collision}")


def _run(args: argparse.Namespace) -> None:
    if args.save_images and not (args.trace and args.rgb):
        raise ValueError("--save-images needs --trace and --rgb")
    with _agent(args, args.chunk) as agent:
        try:
            episode = agent.run(
                args.task, seed=args.seed, max_steps=args.steps, max_calls=args.max_calls
            )
        finally:
            # Preserve a partial episode even if a later model response fails validation.
            if agent.last_episode is not None:
                if args.trace:
                    agent.last_episode.save(args.trace, images=args.save_images)
                if args.report:
                    agent.last_episode.report(args.report)
    _print_json(episode.summary())


def _compare(args: argparse.Namespace) -> None:
    if len(set(args.chunks)) != len(args.chunks) or len(args.chunks) < 2:
        raise ValueError("Supply at least two different chunk sizes without duplicates")
    if args.model == "text":
        raise ValueError(
            "Text mode has a fixed horizon of 1. Use the Python compare API for custom text harnesses."
        )
    cases = {f"chunk-{size}": partial(_agent, args, size) for size in args.chunks}
    result = compare(
        args.task,
        cases,
        seeds=args.seeds,
        max_steps=args.steps,
        max_calls=args.max_calls,
        output=args.out,
    )
    if args.json:
        _print_json(result.as_dict())
        return
    print(
        f"{'Case':<14} {'Success':>10} {'Steps':>9} {'Calls':>9} {'dCalls':>10} {'Wins':>6} {'Losses':>7}"
    )
    for row in result.summary():
        rate = f"{row['successes']}/{row['scored']}" if row["scored"] else "unscored"
        print(
            f"{row['case']:<14} {rate:>10} {row['mean_steps']:9.2f} {row['mean_calls']:9.2f} "
            f"{row['call_delta']:+10.2f} {row['wins']:6} {row['losses']:7}"
        )
    print(
        f"{len(args.seeds)} seeds. Steps and calls are means. Differences use the first case as baseline."
    )
    if args.out:
        print(f"Summary and recordings: {args.out / 'comparison.json'}")


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            from .starter import create_project

            create_project(args.directory)
            print(f"Created {args.directory}. Run python agent.py from inside that folder.")
            return 0
        if args.command == "share":
            from .sharing import check_bundle, create_bundle

            if args.share_mode == "init":
                create_bundle(
                    args.workflow,
                    args.directory,
                    title=args.title,
                    author=args.author,
                    summary=args.summary,
                    profile=args.profile,
                    tags=args.tags,
                    derived_from=args.derived_from,
                )
            _print_json(check_bundle(args.directory))
            return 0
        if args.command == "assets":
            _assets(args)
            return 0
        if args.command == "score":
            metrics = {name: BUILTIN_METRICS[name] for name in args.metrics}
            rows = []
            for path in args.traces:
                episode = Episode.load(path)
                rows.append(
                    {
                        "trace": str(path),
                        "seed": episode.seed,
                        "metrics": evaluate(episode, metrics),
                    }
                )
            _print_json({"episodes": rows, "metrics": summarize_metrics(rows)})
            return 0
        if args.command == "workflow":
            config = load_workflow(args.config)
            if args.check:
                _print_json(
                    {
                        "valid": True,
                        "backend": config["environment"]["backend"],
                        "harness": config["harness"]["type"],
                    }
                )
                return 0
            keys = {}
            if args.auth:
                for provider in PROVIDERS:
                    key = os.environ.get("ROBOCHORD_" + provider.upper() + "_API_KEY")
                    if key:
                        keys[provider] = key
            bindings = {}
            if args.vision_dir:
                from .models.vision import VisionPlanner

                if config.get("model", {}).get("provider") != "vision":
                    raise ValueError("--vision-dir requires provider vision")
                bindings[config["model"]["name"]] = cache(
                    partial(VisionPlanner.from_local, args.vision_dir)
                )
            _print_json(run_workflow(config, output=args.out, keys=keys, factories=bindings))
            return 0
        if args.command == "inspect":
            env = _env(args.env)
            try:
                state = env.reset(seed=args.seed).state
                _print_json(
                    {
                        "environment": env.label,
                        "task": env.task,
                        "tools": [asdict(t) for t in env.tools],
                        "initial_state": state,
                    }
                )
            finally:
                env.close()
            return 0
        if (
            args.command in ("run", "replay")
            and args.trace
            and args.report
            and args.trace.resolve() == args.report.resolve()
        ):
            raise ValueError("Trace and report need different output paths")
        if args.command == "replay":
            episode = Episode.load(args.trace)
            episode.report(args.report)
            _print_json(episode.summary())
            return 0

        args.model = args.model or ("zero" if args.env == "humanoid" else "demo")
        if args.model not in ("text", "chat") and any(
            v is not None for v in (args.base_url, args.chat_model, args.timeout, args.provider)
        ):
            raise ValueError("Endpoint options require --model chat or --model text")
        if args.env == "tabletop" and args.rgb:
            raise ValueError("Tabletop is symbolic and does not provide camera frames")
        if args.task is None:
            args.task = Tabletop.task if args.env == "tabletop" else PRESETS[args.env][1]
        args.steps = args.steps or (10 if args.model == "zero" else 50)
        if args.command == "run":
            _run(args)
        else:
            _compare(args)
    except (ValueError, ImportError, OSError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        print("Run interrupted", file=sys.stderr)
        return 130
    return 0
