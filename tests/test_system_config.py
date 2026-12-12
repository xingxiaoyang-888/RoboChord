"""Exercise System 2/1/0 recipes, provider bindings and fail-fast validation."""

import base64
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from robochord import Episode, build_agent, load_workflow, run_workflow, validate_workflow
from robochord.cli import main
from robochord.control import NativeControl
from robochord.models import DemoPolicy
from robochord.system210 import GoalPlanner, System210, SystemModels

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TABLETOP = CONFIGS / "system210.yaml"
REACH = CONFIGS / "system210-reach.yaml"


def test_system_recipes_and_trace(tmp_path):
    for path in (TABLETOP, REACH):
        assert main(["workflow", str(path), "--check"]) == 0
    rows = run_workflow(load_workflow(TABLETOP), output=tmp_path)
    assert [row["seed"] for row in rows] == [2, 7]
    for row in rows:
        episode = Episode.load(tmp_path / f"seed-{row['seed']}.json")
        assert episode.summary() == row
        assert episode.success and len(episode.steps) == 6
        assert [decision.roles for decision in episode.decisions] == [
            ("system2", "system1"),
            (),
            (),
            ("system1",),
            (),
            ("system2",),
        ]


def test_nested_policy_and_architecture_are_non_mutating_aliases(tmp_path):
    canonical = load_workflow(TABLETOP)
    raw = deepcopy(canonical)
    harness = raw["harness"]
    harness["architecture"] = harness.pop("type")
    harness["system1"]["model"] = raw.pop("model")
    before = deepcopy(raw)
    path = tmp_path / "workflow.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert load_workflow(path) == canonical
    validate_workflow(raw)
    with build_agent(raw) as agent:
        assert isinstance(agent.harness, System210)
        assert isinstance(agent.model, SystemModels)
        assert isinstance(agent.model.planner, GoalPlanner)
        assert isinstance(agent.model.policy, DemoPolicy)
    assert all(row["success"] for row in run_workflow(raw))
    assert raw == before


def test_system2_can_be_omitted():
    cfg = load_workflow(TABLETOP)
    del cfg["harness"]["system2"]
    with build_agent(cfg) as agent:
        assert agent.model.planner is None
        episode = agent.run(agent.env.task, max_steps=6, max_calls=2)
        assert episode.success and episode.model_calls == 2


def test_schedule_honors_non_divisor_rates_and_flags(monkeypatch):
    cfg = load_workflow(REACH)
    h = cfg["harness"]
    h["system1"]["frequency"] = 7
    h["system2"]["replanning"] = "hybrid"
    h["communication"] = {"mode": "asynchronous", "interruptible": False, "action_buffer": False}
    monkeypatch.setattr("robochord.workflow._environment", lambda env: Mock())
    with build_agent(cfg) as agent:
        schedule = agent.harness.schedule
        assert (schedule.planner_hz, schedule.policy_hz, schedule.control_hz) == (2, 7, 25)
        assert schedule.mode == "asynchronous" and schedule.replanning == "hybrid"
        assert not schedule.interruptible and not schedule.action_buffer


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("harness", "architecture", "system210"),
        ("harness", "system2", None),
        ("harness", "chunk", 3),
        ("system2", "model", {"provider": "zero"}),
        ("system2", "model", {"provider": "vla", "name": "openpi"}),
        ("system2", "model", {"provider": "demo", "api_key": "no"}),
        ("system2", "frequency", None),
        ("system2", "frequency", 11),
        ("system2", "replanning", "always"),
        ("system1", "model", {"provider": "local", "name": "duplicate"}),
        ("system1", "frequency", 11),
        ("system1", "frequency", 5),
        ("system1", "action_chunk", False),
        ("system0", "frequency", 10.0),
        ("system0", "controller", "invalid"),
        ("system0", "controller", "local"),
        ("system0", "controller", "reach"),
        ("system0", "gain", 0.8),
        ("communication", "mode", "typo"),
        ("communication", "interruptible", 0),
        ("communication", "action_buffer", "yes"),
        ("communication", "extra", True),
    ],
)
def test_system_preflight_rejects_invalid_config(section, field, value):
    cfg = load_workflow(TABLETOP)
    h = cfg["harness"]
    (h if section == "harness" else h[section])[field] = value
    with pytest.raises(ValueError):
        validate_workflow(cfg)


def test_system_preflight_rejects_missing_frequencies():
    for name in ("system2", "system1", "system0"):
        cfg = load_workflow(TABLETOP)
        del cfg["harness"][name]["frequency"]
        with pytest.raises(ValueError, match="frequency"):
            validate_workflow(cfg)


@pytest.mark.parametrize("task", ["reach", "pick", "hand", "PandaReach-v0"])
def test_control_clock_matches_simulator(task):
    cfg = load_workflow(TABLETOP)
    bullet = task == "PandaReach-v0"
    cfg["environment"] = {"backend": "pybullet" if bullet else "mujoco", "task": task}
    h = cfg["harness"]
    h["system0"]["frequency"] = h["system1"]["frequency"] = 20
    with pytest.raises(ValueError, match="system0.frequency"):
        validate_workflow(cfg)
    h["system0"]["frequency"] = h["system1"]["frequency"] = 10 if bullet else 25
    validate_workflow(cfg)


def test_reach_expects_absolute_targets_and_positive_gain():
    cfg = load_workflow(REACH)
    cfg["harness"]["system0"]["gain"] = False
    with pytest.raises(ValueError, match="gain"):
        validate_workflow(cfg)
    cfg = load_workflow(REACH)
    for model in ({"provider": "vla", "name": "openpi"}, {"provider": "zero"}):
        cfg["model"] = model
        with pytest.raises(ValueError, match="XYZ"):
            validate_workflow(cfg)


def test_rgb_alone_cannot_adapt_a_skill_ranker_to_delegate_or_reach():
    cfg = load_workflow(REACH)
    cfg["environment"]["rgb"] = True
    for slot in (cfg, cfg["harness"]["system2"]):
        slot["model"] = {"provider": "vision", "name": "ranker"}
        with pytest.raises(ValueError):
            validate_workflow(cfg)
        slot["model"] = {"provider": "demo"}


def test_local_factories_bound_afresh_for_every_seed():
    cfg = load_workflow(TABLETOP)
    h = cfg["harness"]
    cfg["model"] = {"provider": "local", "name": "policy"}
    h["system2"]["model"] = {"provider": "local", "name": "planner"}
    h["system0"].update(controller="local", name="controller")
    factories = {
        "policy": Mock(side_effect=DemoPolicy),
        "planner": Mock(side_effect=GoalPlanner),
        "controller": Mock(side_effect=NativeControl),
    }
    rows = run_workflow(cfg, factories=factories)
    assert all(row["success"] for row in rows)
    assert all(factory.call_count == 2 for factory in factories.values())


def test_local_controller_requires_trusted_binding():
    cfg = load_workflow(TABLETOP)
    cfg["harness"]["system0"].update(controller="local", name="feedback")
    with pytest.raises(ValueError, match="Bind feedback"):
        build_agent(cfg)
    for factory in (object, lambda: None):
        with pytest.raises(ValueError):
            build_agent(cfg, factories={"feedback": factory})


def test_tool_planner_and_vla_policy_with_stub_inference(monkeypatch):
    from robochord import Action, Observation, Tool, Transition

    cfg = load_workflow(REACH)
    h = cfg["harness"]
    h["system2"]["model"] = {
        "provider": "anthropic",
        "name": "planner",
        "base_url": "https://example.invalid",
    }
    h["system0"] = {"controller": "native", "frequency": 25}
    h["system1"]["frequency"] = 25
    cfg["model"] = {"provider": "vla", "name": "openpi"}
    action = [0.1, 0.2, 0.3, 0.0]
    policy = SimpleNamespace(infer=Mock(return_value={"actions": [action]}))
    bindings = {"openpi": lambda: {"policy": policy, "encode": lambda req: {}}}
    env = Mock(tools=(Tool("control", "Act", {"type": "object"}),))
    env.reset.return_value = Observation({})
    env.step.return_value = Transition(Observation({}), 0.0, success=True)
    monkeypatch.setattr("robochord.workflow._environment", lambda spec: env)
    with build_agent(cfg, factories=bindings, keys={"anthropic": "test-key"}) as agent:
        assert agent.model.planner._key == "test-key"
        policy.infer.assert_not_called()
        delegate = Action("delegate", {"instruction": "move up"})
        monkeypatch.setattr(agent.model.planner, "propose", lambda req: [delegate])
        agent.run("reach")
    policy.infer.assert_called_once_with({"prompt": "move up"})
    env.step.assert_called_once_with(Action("control", {"values": action}))
    h["system2"]["model"]["mode"] = "text"
    with pytest.raises(ValueError, match="Text mode"):
        validate_workflow(cfg)


def test_system_vla_template_routes_rgb_subgoals_and_interrupts_a_chunk(monkeypatch):
    from robochord import Action, Observation, Tool, Transition

    httpx = pytest.importorskip("httpx")
    cfg = load_workflow(CONFIGS / "system210-vla.yaml")

    def reply(goal):
        call = {"type": "tool_use", "name": "delegate", "input": {"instruction": goal}}
        return httpx.Response(200, json={"stop_reason": "tool_use", "content": [call]})

    post = Mock(side_effect=[reply("approach"), reply("grasp")])
    monkeypatch.setattr(httpx, "post", post)
    frames = [b"\xff\xd8" + bytes([i]) + b"\xff\xd9" for i in range(15)]
    observations = [Observation({"tick": i}, frame) for i, frame in enumerate(frames)]
    env = Mock(tools=(Tool("control", "Act", {"type": "object"}),))
    env.reset.return_value = observations[0]
    env.step.side_effect = [
        Transition(observations[i], 0.0, success=i == 14) for i in range(1, 15)
    ]
    simulator = Mock(return_value=env)
    monkeypatch.setattr("robochord.workflow._environment", simulator)

    def infer(inputs):
        grip = 1.0 if inputs["prompt"] == "approach" else -1.0
        return {"actions": [[0.0, 0.0, 0.0, grip]] * 4}

    policy = SimpleNamespace(infer=Mock(side_effect=infer))

    def factory():
        return {"policy": policy, "encode": lambda req: {"image": req.turn.observation.image}}

    (row,) = run_workflow(cfg, factories={"openpi": factory}, keys={"anthropic": "test-only"})
    simulator.assert_called_once_with({"backend": "mujoco", "task": "pick", "rgb": True})
    env.reset.assert_called_once_with(seed=7)
    assert row["model_calls"] == 7 and row["steps"] == 14
    for sent, tick in zip(post.call_args_list, (0, 13), strict=True):
        assert sent.args == ("https://planner.example.invalid/v1/messages",)
        assert sent.kwargs["headers"]["x-api-key"] == "test-only"
        payload = sent.kwargs["json"]
        assert [tool["name"] for tool in payload["tools"]] == ["delegate"]
        image, text = payload["messages"][0]["content"]
        assert base64.b64decode(image["source"]["data"]) == frames[tick]
        assert json.loads(text["text"])["observation"] == {"tick": tick}
    assert [call.args[0] for call in policy.infer.call_args_list] == [
        {"prompt": "approach" if t < 13 else "grasp", "image": frames[t]}
        for t in (0, 4, 8, 12, 13)
    ]
    # The new goal at tick 13 replaces all three queued open-gripper commands.
    assert env.step.call_args.args == (Action("control", {"values": [0.0, 0.0, 0.0, -1.0]}),)


@pytest.mark.sim
def test_reach_feedback_recipe(tmp_path):
    pytest.importorskip("gymnasium_robotics")
    (row,) = run_workflow(load_workflow(REACH), output=tmp_path)
    episode = Episode.load(tmp_path / f"seed-{row['seed']}.json")
    assert episode.success
    assert episode.decisions[0].roles == ("system2", "system1")
    assert episode.decisions[1].roles == ()
    assert episode.decisions[5].roles == ("system1",)
    assert episode.decisions[13].roles == ("system2",)
    assert episode.steps[0].action != episode.steps[1].action
