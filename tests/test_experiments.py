import json

import pytest

from robochord import (
    Action,
    Agent,
    Chunked,
    ContractError,
    Episode,
    Observation,
    Request,
    Skill,
    SkillHarness,
    Stepwise,
    Tool,
    Turn,
    compare,
)
from robochord.cli import main
from robochord.envs import Tabletop
from robochord.models import DemoPolicy


def _agent():
    return Agent(DemoPolicy(), Stepwise(), Tabletop())


def _cases():
    return {"slow": _agent, "fast": lambda: Agent(DemoPolicy(), Chunked(3), Tabletop())}


def test_paired_comparison(tmp_path):
    sweep = compare(Tabletop.task, _cases(), seeds=range(3), output=tmp_path)
    summary = sweep.summary()
    assert len(sweep.rows) == 6
    assert summary[0]["mean_calls"] == 6 and summary[1]["mean_calls"] == 2
    assert summary[1]["call_delta"] == -4 and summary[1]["paired"] == 3
    assert summary[1]["wins"] == summary[1]["losses"] == 0
    data = json.loads((tmp_path / "comparison.json").read_text())
    assert data["summary"] == summary and data["baseline"] == "slow"
    for row in data["rows"]:
        assert Episode.load(tmp_path / row["trace"]).success
    with pytest.raises(ValueError, match="empty"):
        compare(Tabletop.task, _cases(), seeds=[1], output=tmp_path)


def test_disallow_unmatched_start():
    class Different(Tabletop):
        def reset(self, *, seed):
            return super().reset(seed=seed + 1)

    class NeverCalled:
        def propose(self, request):
            pytest.fail("Do not spend model calls on mismatched initial states")

    cases = _cases()
    cases["other"] = lambda: Agent(NeverCalled(), Stepwise(), Different())
    with pytest.raises(ValueError, match="Initial"):
        compare("sort", cases, seeds=[7])


@pytest.mark.parametrize("seeds", [[], [-1], [1, 1], [True], [1.5]])
def test_seed_validation(seeds):
    with pytest.raises(ValueError):
        compare("sort", _cases(), seeds=seeds)


def test_unscored_budgets_are_not_wins(tmp_path):
    result = compare("sort", _cases(), seeds=[0], max_calls=0, output=tmp_path)
    assert all(row["success_rate"] is None and row["paired"] == 0 for row in result.summary())
    assert Episode.load(tmp_path / result.rows[0]["trace"]).stop == "call_budget"


def test_skills_validate_expand_record_and_reset(tmp_path):
    calls = []

    class PickColor:
        def propose(self, request):
            turn = request.turn
            assert all(a.name == "sort" for a in turn.history)
            assert [t.name for t in turn.tools] == ["sort"]
            assert turn.tools[0].parameters["required"] == ["color"]
            turn.tools[0].parameters.clear()
            if turn.history:
                assert "color" in turn.history[0].arguments
                turn.history[0].arguments.clear()
            calls.append(len(turn.history))
            return [Action("sort", {"color": turn.observation.state["blocks"][0]})]

    def both(turn: Turn, choice: Action):
        color = choice.arguments.pop("color")
        assert [t.name for t in turn.tools] == ["pick", "place"]
        return [Action("pick", {"block": color}), Action("place", {"bin": color})][
            : turn.remaining
        ]

    skill = Skill(Tool("sort", "Sort one block", {"type": "object", "required": ["color"]}), both)
    with Agent(PickColor(), SkillHarness(Stepwise(), [skill]), Tabletop()) as agent:
        ep = agent.run("sort")
        assert ep.success and ep.model_calls == 3 and len(ep.steps) == 6
        ep.save(tmp_path / "skill.json")
        assert Episode.load(tmp_path / "skill.json") == ep
        assert all(d.skill.name == "sort" and d.skill.arguments["color"] for d in ep.decisions)
        second = agent.run("sort", max_steps=3)
        assert len(second.steps) == 3 and calls == [0, 1, 2, 0, 1]


def test_invalid_skill_never_expands():
    def bad(*args):
        pytest.fail("Unexpected expansion")

    skill = Skill(Tool("other", "unused", {"type": "object"}), bad)
    with pytest.raises(ContractError, match="Unknown tool"):
        Agent(DemoPolicy(), SkillHarness(Stepwise(), [skill]), Tabletop()).run("sort")


def test_stop_between_calls_in_one_decision():
    class Pair:
        def decide(self, turn, model):
            model.propose(Request(turn))
            return model.propose(Request(turn))

    ep = Agent(DemoPolicy(), Pair(), Tabletop()).run("sort", max_calls=1)
    assert ep.stop == "call_budget" and ep.model_calls == 1
    assert not ep.steps and ep.success is None
    assert ep.decisions[0].proposed == 0


def test_final_rule_does_not_require_another_call():
    class Rules:
        def decide(self, turn, model):
            if color := turn.observation.state["held"]:
                return [Action("place", {"bin": color})]
            return model.propose(Request(turn))

    ep = Agent(DemoPolicy(), Rules(), Tabletop()).run("sort", max_calls=3)
    assert ep.success and ep.model_calls == 3


def test_abort_and_preserve_partial_recording(tmp_path):
    class Broken(DemoPolicy):
        def propose(self, request):
            if request.turn.history:
                raise RuntimeError("do not store provider secret")
            return super().propose(request)

    with Agent(Broken(), Stepwise(), Tabletop()) as agent:
        with pytest.raises(RuntimeError):
            agent.run("sort")
        ep = agent.last_episode
        assert ep.stop == "error" and ep.model_calls == 2 and len(ep.steps) == 1
        ep.save(tmp_path / "trace.json")
        assert "provider secret" not in (tmp_path / "trace.json").read_text()
        assert Episode.load(tmp_path / "trace.json") == ep
        with pytest.raises(ValueError):
            agent.run("sort", seed=-1)
        assert agent.last_episode is None


def test_trace_and_state_are_independent():
    class Mutating:
        def decide(self, turn, model):
            plan = model.propose(Request(turn))
            turn.observation.state["blocks"].clear()
            if turn.history:
                turn.history[0].arguments.clear()
            return plan

    ep = Agent(DemoPolicy(), Mutating(), Tabletop()).run("sort")
    assert ep.success and len(ep.initial.state["blocks"]) == 3
    assert ep.steps[0].action.arguments and len(ep.steps[0].observation.state["blocks"]) == 2


def test_trace_roundtrip_and_old_optional_fields(tmp_path):
    ep = _agent().run("sort")
    data = ep.as_dict()
    for key in ("error", "max_calls"):
        data["summary"].pop(key)
    for row in data["decisions"]:
        row.pop("skill", None)
    path = tmp_path / "old.json"
    path.write_text(json.dumps(data))
    assert Episode.load(path) == ep
    data["steps"][0]["decision"] = 500
    path.write_text(json.dumps(data))
    with pytest.raises(ContractError):
        Episode.load(path)


def test_trace_with_images(tmp_path):
    class ImageTable(Tabletop):
        def reset(self, *, seed):
            return Observation(super().reset(seed=seed).state, b"image")

    ep = Agent(DemoPolicy(), Stepwise(), ImageTable()).run("sort")
    ep.save(tmp_path / "a.json", images=True)
    assert Episode.load(tmp_path / "a.json") == ep


@pytest.mark.parametrize(
    "invalid", [{}, ["hello"], {"schema_version": 2}, {"schema_version": 1, "summary": None}]
)
def test_bad_recording(tmp_path, invalid):
    path = tmp_path / "wrong.json"
    path.write_text(json.dumps(invalid))
    with pytest.raises(ContractError):
        Episode.load(path)


def test_cli_compare_inspect_replay(tmp_path, capsys):
    assert main(["inspect", "tabletop"]) == 0
    assert len(json.loads(capsys.readouterr().out)["tools"]) == 2
    assert main(["compare", "--chunks", "1", "3", "--out", str(tmp_path), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)["rows"]
    assert len(rows) == 6
    out = tmp_path / "report.html"
    assert main(["replay", str(tmp_path / rows[0]["trace"]), "--report", str(out)]) == 0
    assert "RoboChord" in out.read_text(encoding="utf-8")


def test_cli_partial_trace(tmp_path, monkeypatch, capsys):
    def invalid(*args):
        return [Action("pick", {"block": "private-reply-value"})]

    monkeypatch.setattr(DemoPolicy, "propose", invalid)
    path = tmp_path / "failed.json"
    with pytest.raises(SystemExit):
        main(["run", "--trace", str(path)])
    assert "private-reply-value" not in capsys.readouterr().err
    assert Episode.load(path).stop == "error"


def test_ctrl_c_preserves_progress(tmp_path, monkeypatch):
    original = DemoPolicy.propose

    def interrupt(self, request):
        if request.turn.history:
            raise KeyboardInterrupt
        return original(self, request)

    monkeypatch.setattr(DemoPolicy, "propose", interrupt)
    path = tmp_path / "interrupt.json"
    assert main(["run", "--trace", str(path)]) == 130
    ep = Episode.load(path)
    assert ep.stop == "error" and len(ep.steps) == 1 and ep.model_calls == 2


@pytest.mark.parametrize("defect", ["trailing", "proposal", "time"])
def test_reject_inconsistent_trace(tmp_path, defect):
    raw = _agent().run("sort").as_dict()
    if defect == "trailing":
        raw["decisions"].append({"model_calls": 0, "proposed": 0, "elapsed_ms": 0})
    if defect == "proposal":
        raw["decisions"][-1]["proposed"] = 100
    if defect == "time":
        raw["summary"]["env_ms"] += 10
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ContractError):
        Episode.load(path)
