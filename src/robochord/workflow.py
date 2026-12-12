"""Declarative workflows. All policy objects and credentials are supplied by the caller."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Hashable, Mapping
from pathlib import Path
from typing import Any

import yaml

from .contracts import Environment, Harness, Model, State
from .envs import GymRobot, Tabletop
from .envs.bridge import make_bridge
from .envs.bullet import PandaReach
from .envs.robotics import PRESETS
from .episode import Episode
from .experiments import _versions
from .harnesses import Chunked, JsonHarness, Stepwise
from .hierarchy import Hierarchical, Team
from .models import DemoPolicy, ZeroPolicy
from .models.providers import PROVIDERS, make_chat
from .models.vla import VLA_FAMILIES, make_vla
from .pick import PickPlanner, make_skills
from .runtime import Agent
from .skills import SkillHarness
from .validation import finite_json, positive

BACKENDS = ("tabletop", "mujoco", "pybullet", "maniskill", "isaaclab")
Factories = Mapping[str, Callable[[], Any]]


class _Loader(yaml.SafeLoader):
    """Reject ambiguous keys and references, including recursive YAML graphs."""

    def compose_node(self, parent: Any, index: Any) -> Any:
        if self.check_event(yaml.AliasEvent):
            raise ValueError("Workflow YAML must not use aliases")
        return super().compose_node(parent, index)

    def construct_mapping(self, node: Any, deep: bool = False) -> dict[Hashable, Any]:
        keys = [self.construct_object(k, deep=True) for k, _ in node.value]
        if not all(isinstance(k, str) for k in keys) or len(keys) != len(set(keys)):
            raise ValueError("Workflow keys must be unique strings")
        return super().construct_mapping(node, deep)


def load_workflow(path: str | Path) -> State:
    """Load and validate a YAML or JSON document without starting any model or simulator."""
    try:
        data = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_Loader)
    except (yaml.YAMLError, RecursionError, TypeError) as exc:
        raise ValueError("Invalid workflow YAML") from exc
    validate_workflow(data)
    return data


def _section(obj: Any, path: str, required: str, optional: str = "") -> None:
    if not isinstance(obj, dict):
        raise ValueError(f"{path} must be a mapping")
    missing = set(required.split()) - obj.keys()
    allowed = (required + " " + optional).split()
    if missing:
        raise ValueError(f"{path} requires {', '.join(sorted(missing))}")
    if any(k not in allowed for k in obj):
        raise ValueError(f"Unknown field in {path}. Allowed fields: {', '.join(allowed)}")


def _string(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected nonempty string at {path}")
    return value


def _http(spec: State, keys: Mapping[str, str]) -> Model[Any]:
    provider = spec["provider"]
    return make_chat(
        provider,
        spec["name"],
        base_url=spec["base_url"],
        mode=spec.get("mode", "tools"),
        api_key=keys.get(provider),
        timeout=spec.get("timeout", 45),
    )


def _validate_model(spec: Any, role: str, env: State, kind: str) -> None:
    if not isinstance(spec, dict):
        raise ValueError(f"Expected a model specification for {role}")
    provider = _string(spec.get("provider"), role + ".provider")
    if provider in PROVIDERS:
        _section(spec, role, "provider name base_url", "timeout mode")
        _http(spec, {})
        if (spec.get("mode") == "text") != (kind == "json"):
            raise ValueError("Text mode requires the json harness, and vice versa")
    elif provider in ("vla", "local", "vision"):
        _section(spec, role, "provider name")
        name = _string(spec["name"], role + ".name")
        if provider == "vla" and (
            name not in VLA_FAMILIES
            or env["backend"] == "tabletop"
            or kind in ("skills", "json")
            or (kind == "hierarchical" and role != "executor")
        ):
            raise ValueError("Select a known VLA family for a continuous action executor")
        if provider == "vla" and name == "openvla" and not env.get("rgb"):
            raise ValueError("OpenVLA requires rgb")
        if provider == "vision" and (kind != "skills" or not env.get("rgb")):
            raise ValueError("VisionPlanner requires the skills harness and RGB")
    elif provider in ("demo", "zero"):
        _section(spec, role, "provider")
        if kind == "json" or (kind == "hierarchical" and role != "executor"):
            raise ValueError(f"Choose a tool-calling or local model for {role}")
        if provider == "zero" and (kind == "skills" or env["backend"] == "tabletop"):
            raise ValueError("The zero policy needs continuous actions")
        if provider == "demo" and (
            env["backend"] in ("maniskill", "isaaclab") or env.get("task") == "humanoid"
        ):
            raise ValueError("Choose zero or provide a suitable controller for this task")
    else:
        raise ValueError(f"Unknown provider for {role}")


def _seeds(ev: State) -> range | list[int]:
    if "seeds" in ev:
        seeds = ev["seeds"]
        if "episodes" in ev or "seed" in ev or not isinstance(seeds, list) or not seeds:
            raise ValueError("Use seeds or seed with episodes")
        for seed in seeds:
            positive(seed, "seed", allow_zero=True)
        if len(set(seeds)) != len(seeds):
            raise ValueError("Repeated seeds would overwrite recordings")
        return seeds
    start, count = ev.get("seed", 0), ev.get("episodes", 1)
    positive(start, "seed", allow_zero=True)
    positive(count, "episodes")
    return range(start, start + count)


def validate_workflow(config: State) -> None:
    finite_json(config)
    _section(config, "workflow", "model harness environment", "evaluation task")
    if "task" in config:
        _string(config["task"], "task")
    env = config["environment"]
    _section(env, "environment", "backend", "task rgb device")
    backend, task = env["backend"], env.get("task")
    if backend not in BACKENDS:
        raise ValueError("Unknown environment backend")
    if type(env.get("rgb", False)) is not bool:
        raise ValueError("rgb must be a boolean")
    if backend == "tabletop" and ("task" in env or env.get("rgb")):
        raise ValueError("Tabletop has a fixed task and no camera")
    if backend == "mujoco" and (not isinstance(task, str) or task not in PRESETS):
        raise ValueError("Choose a MuJoCo preset: " + ", ".join(PRESETS))
    if backend == "pybullet" and task != "PandaReach-v0":
        raise ValueError("Expected PandaReach-v0 for pybullet")
    if backend in ("isaaclab", "maniskill"):
        if not re.fullmatch(r"[\w./-]+-v[0-9]+", _string(task, "environment.task")):
            raise ValueError("Expected a registered task ID")
        if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", _string(env.get("device", "cpu"), "device")):
            raise ValueError("Expected cpu, cuda or cuda:N")
    elif "device" in env:
        raise ValueError("Device selection is for maniskill and isaaclab")
    h = config["harness"]
    _section(h, "harness", "type", "chunk executor verifier retries")
    kind = h["type"]
    if kind == "hierarchical":
        _section(h, "harness", "type executor", "chunk verifier retries")
        _validate_model(h["executor"], "executor", env, kind)
        if "verifier" in h:
            _validate_model(h["verifier"], "verifier", env, kind)
        Hierarchical(h.get("chunk", 1), verify="verifier" in h, retries=h.get("retries", 0))
    elif kind == "chunked":
        _section(h, "harness", "type chunk")
        positive(h["chunk"], "chunk")
    elif kind in ("stepwise", "json", "skills"):
        _section(h, "harness", "type")
        if kind == "skills" and (backend, task) != ("mujoco", "pick"):
            raise ValueError("The built-in skills require mujoco/pick")
    else:
        raise ValueError("Unknown harness type")
    _validate_model(config["model"], "model", env, kind)
    ev = config.get("evaluation", {})
    _section(ev, "evaluation", "", "seed seeds episodes max_steps max_calls record_video")
    _seeds(ev)
    positive(ev.get("max_steps", 50), "max_steps")
    if "max_calls" in ev:
        positive(ev["max_calls"], "max_calls", allow_zero=True)
    if type(ev.get("record_video", False)) is not bool or (
        ev.get("record_video") and not env.get("rgb")
    ):
        raise ValueError("record_video must be boolean and requires rgb when enabled")


def _environment(env: State) -> Environment:
    backend, rgb = env["backend"], env.get("rgb", False)
    if backend == "tabletop":
        return Tabletop()
    if backend == "mujoco":
        return GymRobot(env["task"], rgb=rgb)
    if backend == "pybullet":
        return PandaReach(rgb=rgb)
    return make_bridge(backend, env["task"], rgb=rgb, device=env.get("device", "cpu"))


def build_agent(
    config: State,
    *,
    factories: Factories | None = None,
    keys: Mapping[str, str] | None = None,
) -> Agent[Any]:
    """The caller owns any external clients, weights and their resources."""
    validate_workflow(config)
    model, harness = _components(config, factories, keys)
    return Agent(model, harness, _environment(config["environment"]))


def _components(
    config: State,
    factories: Factories | None,
    keys: Mapping[str, str] | None,
) -> tuple[Model[Any], Harness[Any]]:
    h, env = config["harness"], config["environment"]

    def resolve(spec: State) -> Model[Any]:
        provider = spec["provider"]
        if provider in PROVIDERS:
            return _http(spec, keys or {})
        if provider == "zero":
            return ZeroPolicy()
        if provider == "demo":
            if h["type"] == "skills":
                return PickPlanner()
            if env.get("task") == "hand":
                from .models.hand import HandReachPolicy

                return HandReachPolicy()
            return DemoPolicy()
        name = spec["name"]
        if not factories or name not in factories:
            raise ValueError(f"Bind {name} using a trusted Python factory before running")
        loaded = factories[name]()
        if provider == "vla":
            if not isinstance(loaded, dict) or "policy" not in loaded:
                raise ValueError("A VLA factory returns policy and its adapter keyword arguments")
            return make_vla(name, **loaded)
        if not callable(getattr(loaded, "propose", None)):
            raise ValueError("Local model factory must return an adapter with propose(request)")
        return loaded

    model = resolve(config["model"])
    harness: Harness[Any]
    if h["type"] == "hierarchical":
        verifier = resolve(h["verifier"]) if "verifier" in h else None
        model = Team(model, resolve(h["executor"]), verifier)
        harness = Hierarchical(
            h.get("chunk", 1), verify=verifier is not None, retries=h.get("retries", 0)
        )
    elif h["type"] == "skills":
        harness = SkillHarness(Stepwise(), make_skills())
    elif h["type"] == "json":
        harness = JsonHarness()
    elif h["type"] == "chunked":
        harness = Chunked(h["chunk"])
    else:
        harness = Stepwise()
    return model, harness


def run_workflow(
    config: State,
    *,
    output: str | Path | None = None,
    factories: Factories | None = None,
    keys: Mapping[str, str] | None = None,
) -> list[State]:
    """Run one reset per seed. Reuse the simulator, rebuilding role adapters between seeds."""
    validate_workflow(config)
    ev = config.get("evaluation", {})
    root = Path(output) if output else None
    if ev.get("record_video"):
        if root is None:
            raise ValueError("record_video requires an output directory")
        from .video import check_video

        check_video()
    if root:
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            raise ValueError("Please choose an empty workflow output directory")
    rows = []
    with build_agent(config, factories=factories, keys=keys) as agent:
        task = config.get("task", getattr(agent.env, "task", ""))
        for i, seed in enumerate(_seeds(ev)):
            if i:
                agent.model, agent.harness = _components(config, factories, keys)
            try:
                episode = agent.run(
                    task,
                    seed=seed,
                    max_steps=ev.get("max_steps", 50),
                    max_calls=ev.get("max_calls"),
                )
            finally:
                partial = agent.last_episode
                if root and partial is not None:
                    _save(partial, root, ev.get("record_video", False))
            rows.append(episode.summary())
    if root:
        summary = {"versions": _versions(), "episodes": rows}
        (root / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return rows


def _save(episode: Episode, root: Path, video: bool) -> None:
    name = f"seed-{episode.seed}"
    episode.save(root / f"{name}.json", images=True)
    episode.report(root / f"{name}.html")
    if video and episode.steps and episode.stop != "error":
        from .video import write_video

        write_video(episode, root / f"{name}.mp4")
