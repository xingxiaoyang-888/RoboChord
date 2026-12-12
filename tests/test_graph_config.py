"""Exercise graph recipes end to end with local factories and no optional dependencies."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from robochord import (
    Action,
    ContractError,
    Episode,
    Request,
    build_agent,
    load_workflow,
    run_workflow,
    validate_workflow,
)
from robochord.cli import main

RECIPE = Path(__file__).resolve().parents[1] / "configs" / "graph.yaml"


def test_offline_graph_records_branch_choices_and_measurements(tmp_path):
    assert main(["workflow", str(RECIPE), "--check"]) == 0
    rows = run_workflow(load_workflow(RECIPE), output=tmp_path)
    assert [row["seed"] for row in rows] == [2, 7]
    for row in rows:
        episode = Episode.load(tmp_path / f"seed-{row['seed']}.json")
        assert episode.summary() == row
        assert episode.metrics == {
            "calls_per_step": 0.5,
            "inference_fraction": 0.5,
            "action_switches": 5,
        }
        assert [d.path for d in episode.decisions] == [
            ("inspect", "choose"),
            ("inspect", "release"),
        ] * 3
        assert [d.calls for d in episode.decisions] == [("picker",), ()] * 3
        assert len(episode.steps[-1].observation.state["sorted"]) == 3
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["metrics"]["calls_per_step"] == {"count": 2, "mean": 0.5}


def _graph(nodes, *aliases):
    return {
        "models": {alias: {"provider": "local", "name": alias} for alias in aliases},
        "environment": {"backend": "tabletop"},
        "harness": {"type": "graph", "start": "start", "nodes": nodes, "max_hops": 4},
    }


def test_delegate_hands_off_a_subgoal_and_clips_policy_horizon():
    cfg = _graph(
        {
            "start": {"type": "delegate", "model": "high", "next": "act"},
            "act": {"type": "propose", "model": "low", "chunk": 8, "instruction": "Use color"},
        },
        "high",
        "low",
    )

    def plan(req):
        assert req.role == "high" and [t.name for t in req.turn.tools] == ["delegate"]
        return [Action("delegate", {"instruction": "mint"})]

    def execute(req):
        assert req.turn.task == "mint" and req.instruction == "Use color"
        assert req.role == "low" and req.max_actions == 2
        assert [t.name for t in req.turn.tools] == ["pick", "place"]
        return [Action("pick", {"block": "mint"}), Action("place", {"bin": "mint"})]

    bindings = {
        "high": lambda: SimpleNamespace(propose=plan),
        "low": lambda: SimpleNamespace(propose=execute),
    }
    with build_agent(cfg, factories=bindings) as agent:
        ep = agent.run("sort", max_steps=2)
    assert ep.decisions[0].calls == ("high", "low")
    assert ep.steps[-1].observation.state["sorted"] == ["mint"]


def test_local_review_node_can_retry_non_action_replies():
    cfg = _graph(
        {
            "start": {"type": "propose", "model": "color", "save_as": "choice", "next": "check"},
            "check": {"type": "local", "name": "review"},
        },
        "color",
    )
    replies = iter(["missing", "indigo"])

    def review(ctx):
        choice = ctx.scratch["choice"]
        if choice not in ctx.turn.observation.state["blocks"]:
            return "start"
        return [Action("pick", {"block": choice})]

    bindings = {
        "color": lambda: SimpleNamespace(propose=lambda req: next(replies)),
        "review": lambda: review,
    }
    with build_agent(cfg, factories=bindings) as agent:
        ep = agent.run("pick", max_steps=1)
    assert ep.decisions[0].path == ("start", "check", "start", "check")
    assert ep.decisions[0].calls == ("color", "color")
    assert ep.steps[0].observation.state["held"] == "indigo"


def test_conditional_cycle_uses_hop_budget_and_preserves_a_partial_trace(tmp_path):
    cfg = load_workflow(RECIPE)
    cfg["harness"]["nodes"]["inspect"]["then"] = "inspect"
    del cfg["harness"]["nodes"]["choose"]
    cfg["models"] = {}
    with pytest.raises(ContractError, match="max_hops"):
        run_workflow(cfg, output=tmp_path)
    ep = Episode.load(tmp_path / "seed-2.json")
    assert ep.stop == "error" and not ep.steps and not ep.model_calls
    assert ep.decisions[0].path == ("inspect", "inspect")


@pytest.mark.parametrize(
    "node",
    [
        {"type": "propose", "model": "missing"},
        {"type": "propose", "model": "policy", "save_as": "choice"},
        {"type": "propose", "model": "policy", "save_as": "subgoal", "next": "start"},
        {"type": "delegate", "model": "policy", "next": "missing"},
        {"type": "delegate", "model": "policy", "next": "start"},
        {
            "type": "act",
            "action": "place",
            "arguments": {"bin": "mint"},
            "from_state": {"bin": "held"},
        },
        {"type": "local", "name": "review", "import": "untrusted"},
    ],
)
def test_graph_rejects_invalid_references_and_arguments_before_binding(node):
    with pytest.raises(ValueError):
        validate_workflow(_graph({"start": node}, "policy"))


def test_disconnected_local_node_cannot_disable_static_checks():
    cfg = load_workflow(RECIPE)
    cfg["harness"]["nodes"]["unused"] = {"type": "local", "name": "review"}
    with pytest.raises(ValueError, match="Unreachable"):
        validate_workflow(cfg)


@pytest.mark.parametrize(
    "model",
    [{"provider": "demo"}, {"provider": "zero"}, {"provider": "vla", "name": "openpi"}],
)
def test_native_action_policy_cannot_delegate(model):
    cfg = _graph(
        {
            "start": {"type": "delegate", "model": "planner", "next": "act"},
            "act": {"type": "propose", "model": "policy"},
        },
        "policy",
    )
    cfg["environment"] = {"backend": "mujoco", "task": "reach"}
    cfg["models"]["planner"] = model
    with pytest.raises(ValueError, match="Delegate"):
        validate_workflow(cfg)


def test_text_model_requires_an_intermediate_proposal():
    cfg = _graph(
        {
            "start": {"type": "propose", "model": "text", "save_as": "plan", "next": "parse"},
            "parse": {"type": "local", "name": "decode"},
        }
    )
    cfg["models"]["text"] = {
        "provider": "openai",
        "base_url": "https://example.invalid/v1",
        "name": "writer",
        "mode": "text",
    }
    validate_workflow(cfg)
    nodes = cfg["harness"]["nodes"]
    del nodes["start"]["save_as"]
    nodes["start"]["type"] = "delegate"
    with pytest.raises(ValueError, match="save_as"):
        validate_workflow(cfg)
    cfg["harness"]["nodes"] = {"start": {"type": "propose", "model": "text"}}
    with pytest.raises(ValueError, match="save_as"):
        validate_workflow(cfg)


@pytest.mark.parametrize("named", [False, True])
def test_local_harness_can_use_a_single_or_named_model(named):
    cfg = load_workflow(RECIPE)
    cfg["harness"] = {"type": "local", "name": "custom"}
    if not named:
        cfg["model"] = cfg.pop("models")["picker"]

    class Custom:
        def decide(self, turn, model):
            return model.propose(Request(turn, max_actions=2, role="picker"))

    validate_workflow(cfg)
    with pytest.raises(ValueError, match="Bind custom"):
        build_agent(cfg)
    with pytest.raises(ValueError, match="decide"):
        build_agent(cfg, factories={"custom": object})
    with build_agent(cfg, factories={"custom": Custom}) as agent:
        ep = agent.run("sort", max_steps=6, max_calls=3)
    assert len(ep.steps) == 6 and ep.model_calls == 3
    assert ep.decisions[0].calls == (("picker",) if named else ())
