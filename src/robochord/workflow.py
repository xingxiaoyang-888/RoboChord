"""Declarative workflows. All policy objects and credentials are supplied by the caller."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Hashable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml

from ._schema import _section, _string
from .contracts import Environment, Harness, Model, State
from .control import NativeControl, ReachControl, ReachPolicy
from .embodiment import EmbodiedEnv, ReachEmbodiment
from .envs import GymRobot, Tabletop
from .envs.bridge import make_bridge
from .envs.bullet import PandaReach
from .envs.robotics import PRESETS
from .episode import Episode
from .evaluation import (
    BUILTIN_METRICS,
    Metric,
    evaluate,
    summarize_metrics,
    validate_metrics,
    validate_scores,
)
from .experiments import _versions
from .graph import ModelRouter, validate_name
from .graph_config import build_graph, check_graph
from .harnesses import Chunked, JsonHarness, Stepwise
from .hierarchy import Hierarchical, Team
from .models import DemoPolicy, ZeroPolicy
from .models.providers import PROVIDERS, make_chat
from .models.vla import VLA_FAMILIES, make_vla
from .pick import PickPlanner, make_skills
from .runtime import Agent
from .skills import SkillHarness
from .system210 import GoalPlanner, Schedule, System210, SystemModels
from .validation import finite_json, positive

BACKENDS = ("tabletop", "mujoco", "scene", "pybullet", "maniskill", "isaaclab", "local")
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
    """Load validated YAML or JSON, normalizing System 1 to the top-level model."""
    try:
        data = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_Loader)
    except (yaml.YAMLError, RecursionError, TypeError) as exc:
        raise ValueError("Invalid workflow YAML") from exc
    return _validated(data)


def _bind(factories: Factories | None, name: str) -> Any:
    if not factories or name not in factories or not callable(factories[name]):
        raise ValueError(f"Bind {name} using a trusted Python factory before running")
    return factories[name]()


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
    if env.get("embodiment", {}).get("type") == "reach" and provider in ("zero", "vla"):
        raise ValueError("The reach embodiment requires a policy that emits reach(xyz)")
    if role == "harness.system2.model":
        if provider == "demo":
            _section(spec, role, "provider")
            return
        if provider not in (*PROVIDERS, "local"):
            raise ValueError(f"Choose a demo, tool-calling or local model for {role}")
    if provider in PROVIDERS:
        _section(spec, role, "provider name base_url", "timeout mode")
        _http(spec, {})
        if kind not in ("graph", "local") and (spec.get("mode") == "text") != (kind == "json"):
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
        if provider == "demo" and env["backend"] == "scene":
            from .assets.scenes import scene_spec

            scene = scene_spec(env["scene"], require_task=True)
            if scene["task"]["type"] != "actuate" and scene.get("robot") != "gantry":
                raise ValueError("The scene demo requires the gantry for manipulation")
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


def _schedule(h: State) -> State:
    s2, s1 = h.get("system2", {}), h["system1"]
    return {
        "control_hz": h["system0"]["frequency"],
        "policy_hz": s1["frequency"],
        "planner_hz": s2.get("frequency"),
        "chunk": s1.get("action_chunk", 1),
        "replanning": s2.get("replanning", "periodic"),
        **h.get("communication", {}),
    }


def _validate_system(h: State, env: State, policy: State) -> None:
    if "system2" in h:
        s2 = h["system2"]
        _section(s2, "harness.system2", "model frequency", "replanning")
        positive(s2["frequency"], "harness.system2.frequency")
        _validate_model(s2["model"], "harness.system2.model", env, "system210")
    _section(
        h.get("communication", {}), "harness.communication", "", "mode interruptible action_buffer"
    )
    s0 = h["system0"]
    _section(s0, "harness.system0", "controller frequency", "gain name")
    schedule = Schedule(**_schedule(h))
    backend, task = env["backend"], env.get("task")
    # Each S0 tick advances the simulator once. Other tasks have a logical clock
    # (Humanoid-v5, for example, has a non-integral step rate).
    if backend == "mujoco" and task in ("reach", "pick", "hand") and schedule.control_hz != 25:
        raise ValueError(f"mujoco/{task} requires system0.frequency of 25 Hz")
    if backend == "pybullet" and schedule.control_hz != 10:
        raise ValueError("PandaReach-v0 requires system0.frequency of 10 Hz")
    if backend == "scene":
        from .envs.scene import CONTROL_HZ

        if schedule.control_hz != CONTROL_HZ:
            raise ValueError(f"Scene workflows require system0.frequency of {CONTROL_HZ} Hz")
    if s0["controller"] == "native":
        _section(s0, "harness.system0", "controller frequency")
        if schedule.policy_hz != schedule.control_hz:
            raise ValueError(
                "A native controller requires matching system1 and system0 frequencies"
            )
    elif s0["controller"] == "reach":
        _section(s0, "harness.system0", "controller frequency", "gain")
        if (backend, task) not in (("mujoco", "reach"), ("pybullet", "PandaReach-v0")):
            raise ValueError(
                "The reach controller requires mujoco/reach or pybullet/PandaReach-v0"
            )
        if policy["provider"] in ("vla", "zero"):
            raise ValueError("The reach controller expects XYZ targets instead of native controls")
        ReachControl(gain=s0.get("gain", 0.8))
    elif s0["controller"] == "local":
        _section(s0, "harness.system0", "controller frequency name")
        _string(s0["name"], "harness.system0.name")
    else:
        raise ValueError("Choose a native, reach or local controller for harness.system0")


def _canonical(config: State) -> State:
    """Normalize the two System 2/1/0 aliases without rewriting the caller's input."""
    _section(config, "workflow", "harness environment", "model models evaluation task")
    h = config["harness"]
    if isinstance(h, dict) and "type" not in h and h.get("architecture") == "system210":
        h = h.copy()
        h["type"] = h.pop("architecture")
        config = {**config, "harness": h}
    if isinstance(h, dict) and h.get("type") in ("graph", "local"):
        if h["type"] == "local":
            _section(h, "harness", "type name")
            _string(h["name"], "harness.name")
        if "models" in config:
            if "model" in config or not isinstance(config["models"], dict):
                raise ValueError("Use a models mapping without a top-level model")
            for alias in config["models"]:
                validate_name(alias)
        elif h["type"] == "graph" or "model" not in config:
            raise ValueError("Supply models for a graph, or model or models for a local harness")
        return config
    if "models" in config:
        raise ValueError("Named models require a graph or local harness")
    if isinstance(h, dict) and h.get("type") == "system210":
        _section(h, "harness", "type system1 system0", "system2 communication")
        s1 = h["system1"]
        _section(s1, "harness.system1", "frequency", "model action_chunk")
        if "model" in s1:
            if "model" in config:
                raise ValueError("Specify model once, at the top level or in harness.system1")
            s1 = s1.copy()
            policy = s1.pop("model")
            config = {**config, "harness": {**h, "system1": s1}, "model": policy}
    else:
        _section(h, "harness", "type", "chunk executor verifier retries")
    if "model" not in config:
        raise ValueError("workflow requires model")
    return config


def validate_workflow(config: State) -> None:
    """Check all sections without loading any user factory or simulator."""
    _validated(config)


def _validated(config: State) -> State:
    finite_json(config)
    config = _canonical(config)
    if "task" in config:
        _string(config["task"], "task")
    env = config["environment"]
    if isinstance(env, dict) and env.get("backend") == "local":
        _section(env, "environment", "backend name", "rgb embodiment")
        _string(env["name"], "environment.name")
    elif isinstance(env, dict) and env.get("backend") == "scene":
        from .assets.scenes import scene_spec

        _section(env, "environment", "backend scene", "rgb embodiment")
        scene_spec(env["scene"], require_task=True)
    else:
        _section(env, "environment", "backend", "task rgb device embodiment")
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
    kind = h["type"]
    if "embodiment" in env:
        body = env["embodiment"]
        _section(body, "environment.embodiment", "type", "name gain")
        if body["type"] == "reach":
            _section(body, "environment.embodiment", "type", "gain")
            if (backend, task) not in (("mujoco", "reach"), ("pybullet", "PandaReach-v0")):
                raise ValueError("The reach embodiment requires FetchReach or PandaReach")
            ReachEmbodiment(gain=body.get("gain", 0.8))
        elif body["type"] == "local":
            _section(body, "environment.embodiment", "type name")
            _string(body["name"], "environment.embodiment.name")
        else:
            raise ValueError("Choose reach or local for environment.embodiment.type")
        if kind == "skills":
            raise ValueError(
                "The built-in skills require the native Fetch observation and actions"
            )
    if "models" in config:
        for alias, spec in config["models"].items():
            _validate_model(spec, "models." + alias, env, kind)
    else:
        _validate_model(config["model"], "model", env, kind)
    if kind == "graph":
        check_graph(h, config["models"])
    elif kind == "local":
        pass  # The factory is supplied by Python. Checking YAML never instantiates it.
    elif kind == "system210":
        _validate_system(h, env, config["model"])
        if "embodiment" in env and h["system0"]["controller"] == "reach":
            raise ValueError("ReachControl requires the native environment, remove embodiment")
    elif kind == "hierarchical":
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
    ev = config.get("evaluation", {})
    _section(ev, "evaluation", "", "seed seeds episodes max_steps max_calls record_video metrics")
    if "metrics" in ev:
        names = ev["metrics"]
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise ValueError("Expected a list of metric names")
        if len(set(names)) != len(names):
            raise ValueError("Expected unique metric names")
        validate_scores(dict.fromkeys(names))
    _seeds(ev)
    positive(ev.get("max_steps", 50), "max_steps")
    if "max_calls" in ev:
        positive(ev["max_calls"], "max_calls", allow_zero=True)
    if type(ev.get("record_video", False)) is not bool or (
        ev.get("record_video") and not env.get("rgb")
    ):
        raise ValueError("record_video must be boolean and requires rgb when enabled")
    return config


def _environment(env: State) -> Environment:
    backend, rgb = env["backend"], env.get("rgb", False)
    if backend == "tabletop":
        return Tabletop()
    if backend == "scene":
        from .envs.scene import SceneEnv

        return SceneEnv(env["scene"], rgb=rgb)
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
    config = _validated(config)
    model, harness = _components(config, factories, keys)
    spec = config["environment"]
    body = spec.get("embodiment")
    adapter = None
    if body is not None:
        if body["type"] == "local":
            adapter = _bind(factories, body["name"])
            if adapter is None:
                raise ValueError("An embodiment factory must return an adapter")
        else:
            adapter = ReachEmbodiment(gain=body.get("gain", 0.8))
    if spec["backend"] == "local":
        env = _bind(factories, spec["name"])
    else:
        env = _environment(spec)
    try:
        if not all(callable(getattr(env, key, None)) for key in ("reset", "step", "close")):
            raise ValueError("An environment factory must return an Environment")
        return Agent(model, harness, EmbodiedEnv(env, adapter) if adapter is not None else env)
    except BaseException:
        if callable(getattr(env, "close", None)):
            env.close()
        raise


def _components(
    config: State,
    factories: Factories | None,
    keys: Mapping[str, str] | None,
) -> tuple[Model[Any], Harness[Any]]:
    h, env = config["harness"], config["environment"]

    def bind(name: str) -> Any:
        return _bind(factories, name)

    def resolve(spec: State) -> Model[Any]:
        provider = spec["provider"]
        if provider in PROVIDERS:
            return _http(spec, keys or {})
        if provider == "zero":
            return ZeroPolicy()
        if provider == "demo":
            if env["backend"] == "scene":
                from .models.scene import ScenePolicy

                return ScenePolicy()
            if h["type"] == "skills":
                return PickPlanner()
            if env.get("embodiment", {}).get("type") == "reach" or (
                h["type"] == "system210" and h["system0"]["controller"] == "reach"
            ):
                return ReachPolicy()
            if env.get("task") == "hand":
                from .models.hand import HandReachPolicy

                return HandReachPolicy()
            return DemoPolicy()
        name = spec["name"]
        loaded = bind(name)
        if provider == "vla":
            if not isinstance(loaded, dict) or "policy" not in loaded:
                raise ValueError("A VLA factory returns policy and its adapter keyword arguments")
            return make_vla(name, **loaded)
        if not callable(getattr(loaded, "propose", None)):
            raise ValueError("Local model factory must return an adapter with propose(request)")
        return loaded

    model: Model[Any]
    if "models" in config:
        model = ModelRouter({name: resolve(spec) for name, spec in config["models"].items()})
    else:
        model = resolve(config["model"])
    harness: Harness[Any]
    if h["type"] == "graph":
        harness = build_graph(h, bind)
    elif h["type"] == "local":
        harness = bind(h["name"])
        if not callable(getattr(harness, "decide", None)):
            raise ValueError("A harness factory must return a Harness with decide(turn, model)")
    elif h["type"] == "system210":
        planner: Model[Any] | None = None
        if "system2" in h:
            spec = h["system2"]["model"]
            planner = GoalPlanner() if spec["provider"] == "demo" else resolve(spec)
        model = SystemModels(policy=model, planner=planner)
        s0 = h["system0"]
        if s0["controller"] == "local":
            controller = bind(s0["name"])
            if controller is None:
                raise ValueError("Local controller factory must return a controller")
        elif s0["controller"] == "reach":
            controller = ReachControl(gain=s0.get("gain", 0.8))
        else:
            controller = NativeControl()
        harness = System210(controller=controller, **_schedule(h))
    elif h["type"] == "hierarchical":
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


def _select_metrics(ev: State, metrics: Mapping[str, Metric] | None) -> dict[str, Metric]:
    if metrics is not None:
        validate_metrics(metrics)
    custom = {} if metrics is None else dict(metrics)
    if custom.keys() & BUILTIN_METRICS.keys():
        raise ValueError("Use distinct names for custom and built-in workflow metrics")
    available = {**BUILTIN_METRICS, **custom}
    selected: dict[str, Metric] = {}
    for key in ev.get("metrics", custom):
        if key not in available:
            raise ValueError(f"Bind {key} using the metrics argument before running")
        selected[key] = available[key]
    return selected


def run_workflow(
    config: State,
    *,
    output: str | Path | None = None,
    factories: Factories | None = None,
    keys: Mapping[str, str] | None = None,
    metrics: Mapping[str, Metric] | None = None,
) -> list[State]:
    """Run one reset per seed. Reuse the simulator, rebuilding role adapters between seeds."""
    config = _validated(config)
    ev = config.get("evaluation", {})
    selected = _select_metrics(ev, metrics)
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
            scored: Episode | None = None
            try:
                episode = agent.run(
                    task,
                    seed=seed,
                    max_steps=ev.get("max_steps", 50),
                    max_calls=ev.get("max_calls"),
                )
                if selected:
                    scored = replace(episode, metrics=evaluate(episode, selected))
                    episode = scored
            finally:
                partial = scored or agent.last_episode
                if root and partial is not None:
                    _save(partial, root, ev.get("record_video", False))
            rows.append(episode.summary())
    if root:
        summary: State = {"versions": _versions(), "episodes": rows}
        if selected:
            summary["metrics"] = summarize_metrics(rows)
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
