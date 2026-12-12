"""Check declarative workflows, cross-model routing and budgets with no external services."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from robochord import (
    Action,
    Agent,
    ContractError,
    Episode,
    Hierarchical,
    Team,
    build_agent,
    load_workflow,
    run_workflow,
    validate_workflow,
)
from robochord.cli import main
from robochord.envs import Tabletop
from robochord.models import DemoPolicy

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_config_examples_and_cli(tmp_path, capsys):
    for name in (
        "tabletop",
        "pybullet",
        "isaaclab",
        "maniskill",
        "remote-vla",
        "pick",
        "vision",
        "hierarchy",
    ):
        assert main(["workflow", str(CONFIGS / f"{name}.yaml"), "--check"]) == 0
    capsys.readouterr()
    assert main(["workflow", str(CONFIGS / "tabletop.yaml"), "--out", str(tmp_path)]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [row["seed"] for row in rows] == [2, 7]
    assert all(row["model_calls"] == 2 and row["success"] for row in rows)
    assert json.loads((tmp_path / "summary.json").read_text())["episodes"] == rows
    assert Episode.load(tmp_path / "seed-7.json").summary() == rows[-1]
    assert (tmp_path / "seed-2.html").is_file()
    with pytest.raises(ValueError, match="empty"):
        run_workflow(load_workflow(CONFIGS / "tabletop.yaml"), output=tmp_path)


@pytest.mark.parametrize(
    "source",
    [
        "model: a\nmodel: b",
        "a: &a [*a]",
        "a: !!python/object:os.system {}",
        "[]",
        "model: {provider: demo}\nenvironment: {backend: tabletop}\nharness: {type: stepwise, tyop: 3}",
    ],
)
def test_reject_ambiguous_or_invalid_yaml(source, tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(source, encoding="utf-8")
    with pytest.raises(ValueError):
        load_workflow(path)


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("evaluation", "seeds", [0, 0]),
        ("evaluation", "seeds", [True]),
        ("evaluation", "episodes", 2),
        ("evaluation", "max_steps", 0),
        ("evaluation", "max_calls", True),
        ("evaluation", "record_video", True),
        ("environment", "rgb", True),
        ("environment", "backend", "unrecognized"),
        ("harness", "chunk", False),
        ("model", "api_key", "irrelevant"),
    ],
)
def test_validate_before_running(section, key, value):
    config = load_workflow(CONFIGS / "tabletop.yaml")
    config[section][key] = value
    with pytest.raises(ValueError):
        validate_workflow(config)


def test_vla_preflight():
    config = load_workflow(CONFIGS / "remote-vla.yaml")
    with pytest.raises(ValueError, match="Bind openvla"):
        build_agent(config)
    config["environment"]["rgb"] = False
    with pytest.raises(ValueError, match="OpenVLA requires"):
        validate_workflow(config)


def test_local_model_recreated_on_every_seed():
    config = load_workflow(CONFIGS / "tabletop.yaml")
    config["model"] = {"provider": "local", "name": "sorter"}
    factory = Mock(side_effect=DemoPolicy)
    assert all(r["success"] for r in run_workflow(config, factories={"sorter": factory}))
    assert factory.call_count == 2


def team(reviews):
    def plan(request):
        if request.instruction:
            assert "rejected" in request.turn.observation.state
            assert "discard me" not in request.instruction
        return [
            Action(
                "delegate", {"instruction": "discard me" if not request.instruction else "sort"}
            )
        ]

    def verify(request):
        candidate = request.turn.observation.state["candidate"]
        assert len(candidate["actions"]) == 2
        return [Action(next(reviews))]

    return Team(SimpleNamespace(propose=plan), DemoPolicy(), SimpleNamespace(propose=verify))


def test_retry_review_and_trace(tmp_path):
    models = team(iter(["reject", "approve", "approve", "approve"]))
    with Agent(models, Hierarchical(2, verify=True, retries=1), Tabletop()) as agent:
        ep = agent.run("Sort", max_calls=12)
    assert ep.success and len(ep.steps) == 6 and ep.model_calls == 12
    assert ep.decisions[0].roles == ("planner", "executor", "verifier") * 2
    assert ep.decisions[0].skill == Action("delegate", {"instruction": "sort"})
    ep.save(tmp_path / "trace.json")
    assert ep == Episode.load(tmp_path / "trace.json")


@pytest.mark.parametrize("limit", range(6))
def test_no_execution_until_all_roles_agree(limit):
    models = team(iter(["reject", "approve"]))
    with Agent(models, Hierarchical(2, verify=True, retries=1), Tabletop()) as agent:
        ep = agent.run("Sort", max_calls=limit)
    assert ep.stop == "call_budget" and not ep.steps
    assert ep.model_calls == limit == len(ep.decisions[0].roles)


def test_no_execution_after_final_rejection(tmp_path):
    models = team(iter(["reject"]))
    with Agent(models, Hierarchical(2, verify=True), Tabletop()) as agent:
        with pytest.raises(ContractError, match="rejected"):
            agent.run("Sort")
        ep = agent.last_episode
        assert ep.model_calls == 3 and not ep.steps and ep.stop == "error"
        ep.save(tmp_path / "error.json")
        assert Episode.load(tmp_path / "error.json") == ep


def test_local_vla_executor_receives_real_delegation(monkeypatch):
    config = load_workflow(CONFIGS / "remote-vla.yaml")
    config["harness"] = {"type": "hierarchical", "executor": {"provider": "vla", "name": "openpi"}}
    config["model"] = {"provider": "local", "name": "planner"}
    config["evaluation"] = {"max_steps": 1}
    from robochord import Observation, Tool, Transition

    env = SimpleNamespace(
        tools=(Tool("control", "Act", {"type": "object"}),),
        reset=lambda **kwargs: Observation({"joints": [0]}),
        step=Mock(return_value=Transition(Observation({}), 0.0, success=True)),
        close=Mock(),
    )
    monkeypatch.setattr("robochord.workflow._environment", lambda spec: env)
    policy = SimpleNamespace(infer=Mock(return_value={"actions": [[0.1, 0.3]]}))
    planner = SimpleNamespace(propose=lambda req: [Action("delegate", {"instruction": "lift"})])
    factories = {
        "planner": lambda: planner,
        "openpi": lambda: {"policy": policy, "encode": lambda req: {}},
    }
    rows = run_workflow(config, factories=factories)
    policy.infer.assert_called_once_with({"prompt": "lift"})
    env.step.assert_called_once_with(Action("control", {"values": [0.1, 0.3]}))
    env.close.assert_called_once()
    assert rows[0]["model_calls"] == 2


@pytest.mark.parametrize("provider", ["openai", "anthropic", "responses", "gemini", "ollama"])
def test_config_http_provider_does_not_read_credentials(provider, monkeypatch):
    monkeypatch.setenv(f"ROBOCHORD_{provider.upper()}_API_KEY", "demo-secret")
    config = load_workflow(CONFIGS / "tabletop.yaml")
    config["model"] = {
        "provider": provider,
        "name": "test-model",
        "base_url": "https://example.invalid",
    }
    with build_agent(config) as agent:
        assert agent.model._key is None
    config["model"]["mode"] = "text"
    with pytest.raises(ValueError):
        validate_workflow(config)
    config["harness"] = {"type": "json"}
    with build_agent(config, keys={provider: "demo-secret"}) as agent:
        assert agent.model._key == "demo-secret"
