"""Cross-boundary tests run without a simulator or provider."""

import json
from dataclasses import replace

import pytest

from robochord import (
    Action,
    Agent,
    Chunked,
    ContractError,
    JsonHarness,
    Observation,
    Request,
    Stepwise,
    Tool,
    Transition,
)
from robochord.cli import main
from robochord.envs import Tabletop
from robochord.models import DemoPolicy


class Fixed:
    def __init__(self, reply):
        self.reply = reply

    def propose(self, request):
        return self.reply


@pytest.mark.parametrize(("harness", "calls"), [(Stepwise(), 6), (Chunked(2), 3), (Chunked(4), 2)])
def test_independent_schedule(harness, calls):
    with Agent(DemoPolicy(), harness, Tabletop()) as agent:
        ep = agent.run(Tabletop.task, seed=7)
        again = agent.run(Tabletop.task, seed=7)
    assert ep.stop == "success"
    assert ep.success and ep.total_reward == 3
    assert len(ep.steps) == 6 and ep.model_calls == calls
    assert ep.initial == again.initial
    assert [s.action for s in ep.steps] == [s.action for s in again.steps]
    assert not ep.initial.state["sorted"]
    assert len(ep.steps[-1].observation.state["sorted"]) == 3


class Lookup:
    def propose(self, request: Request):
        assert not hasattr(request.turn, "reward")
        assert not hasattr(request.turn, "success")
        assert "Available simulator tools" in request.instruction
        state = request.turn.observation.state
        if state["held"] is not None:
            return json.dumps({"name": "place", "arguments": {"bin": state["held"]}})
        return json.dumps({"name": "pick", "arguments": {"block": state["blocks"][-1]}})


def test_model_may_return_raw_text():
    ep = Agent(Lookup(), JsonHarness(), Tabletop()).run(Tabletop.task)
    assert ep.success and ep.model_calls == 6
    assert ep.steps[-1].observation.state["sorted"] == ep.initial.state["blocks"][::-1]


@pytest.mark.parametrize("reply", ["hello", "{}", "[1]", "null", '{"name": "pick"}'])
def test_no_execution_of_free_text(reply):
    with pytest.raises(ContractError):
        Agent(Fixed(reply), JsonHarness(), Tabletop()).run("Sort")


def test_custom_harness_can_skip_or_repeat_queries():
    class Check:
        def decide(self, turn, model):
            if held := turn.observation.state["held"]:
                return [Action("place", {"bin": held})]
            one = model.propose(Request(turn))
            assert one == model.propose(Request(turn))
            return one

    ep = Agent(DemoPolicy(), Check(), Tabletop()).run("Sort")
    assert [d.model_calls for d in ep.decisions] == [2, 0, 2, 0, 2, 0]
    assert ep.success


def test_budget_in_middle_of_plan():
    ep = Agent(DemoPolicy(), Chunked(4), Tabletop()).run("Sort", max_steps=5)
    assert ep.stop == "budget" and not ep.success
    assert len(ep.steps) == 5 and ep.model_calls == 2
    assert ep.decisions[-1].proposed == 1


@pytest.mark.parametrize(
    "bad",
    [
        Action("missing"),
        Action("pick", {}),
        Action("pick", {"block": "unknown"}),
        Action("place", {"bin": "coral", "extra": True}),
        Action("pick", {"block": float("nan")}),
        "bad",
    ],
)
def test_invalid_batch_has_no_partial_side_effects(bad):
    env = Tabletop()
    good = Action("pick", {"block": "coral"})
    with pytest.raises(ContractError):
        Agent(Fixed([good, bad]), Chunked(2), env).run("Sort")
    assert env.held is None and len(env.blocks) == 3


@pytest.mark.parametrize("plan", [[], "free text", [Action("pick", {"block": "mint"})] * 2])
def test_stepwise_enforces_one_action(plan):
    with pytest.raises(ContractError):
        Agent(Fixed(plan), Stepwise(), Tabletop()).run("Sort")


@pytest.mark.parametrize("n", [0, -1, True, 2.5])
def test_bad_limits(n):
    with pytest.raises(ValueError):
        Agent(DemoPolicy(), Stepwise(), Tabletop()).run("Sort", max_steps=n)
    with pytest.raises(ValueError):
        Chunked(n)


@pytest.mark.parametrize(
    ("flags", "reason"),
    [
        ({"success": True}, "success"),
        ({"terminated": True}, "terminated"),
        ({"truncated": True}, "truncated"),
    ],
)
def test_short_circuit_and_close(flags, reason):
    class Stub:
        tools = (Tool("tick", "One tick", {"type": "object"}),)
        closed = False

        def reset(self, *, seed):
            return Observation({})

        def step(self, action):
            return Transition(Observation({}), 0, **flags)

        def close(self):
            self.closed = True

    stub = Stub()
    with Agent(Fixed([Action("tick")] * 3), Chunked(3), stub) as agent:
        ep = agent.run("Stop early")
    assert ep.stop == reason and len(ep.steps) == 1 and stub.closed
    assert ep.success is flags.get("success")


def test_serialization_and_html_escaping(tmp_path):
    payload = "</script><script>alert(1)</script> 你好"
    ep = Agent(DemoPolicy(), Chunked(), Tabletop()).run(payload)
    ep = replace(ep, initial=Observation(ep.initial.state, b"sample"))
    ep.save(tmp_path / "dir/run.json")
    data = json.loads((tmp_path / "dir/run.json").read_text(encoding="utf-8"))
    assert data["schema_version"] == 1 and data["summary"]["task"] == payload
    assert "jpeg" not in data["initial"]
    assert ep.as_dict(images=True)["initial"]["jpeg"] == "c2FtcGxl"
    ep.report(tmp_path / "report.html")
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert payload not in html and "__EPISODE__" not in html
    serialized = html.split('id="trace" type="application/json">')[1].split("</script>")[0]
    assert json.loads(serialized)["summary"]["task"] == payload


def test_cli(tmp_path, capsys):
    out = tmp_path / "run.json"
    assert main(["run", "--chunk", "3", "--trace", str(out)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["model_calls"] == 2 and summary["steps"] == 6
    assert json.loads(out.read_text(encoding="utf-8"))["summary"] == summary


@pytest.mark.parametrize(
    "args",
    [
        ["--model", "chat"],
        ["--rgb"],
        ["--model", "zero"],
        ["--chunk", "0"],
        ["--trace", "x", "--report", "x"],
    ],
)
def test_bad_cli_args(args):
    with pytest.raises(SystemExit) as error:
        main(["run", *args])
    assert error.value.code == 2
