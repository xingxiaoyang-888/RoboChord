"""Metric bindings, offline scoring and paired experiment semantics."""

import json
from dataclasses import replace

import pytest

from robochord import Agent, Chunked, ContractError, Episode, Stepwise, compare, run_workflow
from robochord.cli import main
from robochord.envs import Tabletop
from robochord.evaluation import (
    BUILTIN_METRICS,
    evaluate,
    summarize_metrics,
    validate_metrics,
    validate_scores,
)
from robochord.models import DemoPolicy


def _single():
    return Agent(DemoPolicy(), Stepwise(), Tabletop())


def _chunked():
    return Agent(DemoPolicy(), Chunked(3), Tabletop())


def test_builtin_denominators_and_step_numbering():
    with _chunked() as agent:
        episode = agent.run(Tabletop.task, seed=2)
        limited = agent.run(Tabletop.task, max_calls=0)
    assert evaluate(episode, BUILTIN_METRICS) == {
        "action_switches": 5,
        "inference_fraction": 1,
        "first_positive_step": 2,
        "calls_per_step": pytest.approx(1 / 3),
    }
    assert evaluate(limited, BUILTIN_METRICS) == {
        "action_switches": 0,
        "inference_fraction": 0,
        "first_positive_step": None,
        "calls_per_step": None,
    }
    assert evaluate(replace(limited, decisions=()), BUILTIN_METRICS)["inference_fraction"] is None


def test_tool_name_switches_ignore_different_arguments():
    with _single() as agent:
        episode = agent.run("sort", max_steps=3)
    episode = replace(episode, steps=episode.steps[::2])
    assert episode.steps[0].action.arguments != episode.steps[1].action.arguments
    assert evaluate(episode, BUILTIN_METRICS)["action_switches"] == 0


def test_metric_isolation_and_offline_rescoring(tmp_path):
    with _single() as agent:
        episode = agent.run("sort")
    path = tmp_path / "raw.json"
    episode.save(path)
    loaded = Episode.load(path)

    def mutate(ep):
        ep.initial.state.clear()
        ep.steps[0].action.arguments.clear()
        ep.steps[0].observation.state["blocks"].clear()
        return None

    def original(ep):
        assert ep == episode
        return len(ep.initial.state["blocks"])

    scores = evaluate(loaded, {"unknown": mutate, "积木数量": original})
    assert scores == {"unknown": None, "积木数量": 3}
    assert episode == loaded
    scored = replace(loaded, metrics=scores)
    scored.save(tmp_path / "new.json")
    assert Episode.load(tmp_path / "new.json") == scored
    assert Episode.load(path).metrics is None
    scored.summary()["metrics"].clear()
    assert scored.metrics == scores


@pytest.mark.parametrize("name", [None, 1, "", " ", " leading", "a\nb", "ends "])
def test_validate_names(name):
    with pytest.raises(ValueError, match="metric names"):
        validate_metrics({name: len})
    with pytest.raises(ValueError, match="metric names"):
        validate_scores({name: None})


@pytest.mark.parametrize("metrics", [{"bad": 0}, ["x"], "function"])
def test_validate_before_creating_agent(metrics, tmp_path):
    def never():
        pytest.fail("Invalid metrics must be rejected before creating the agent")

    with pytest.raises(ValueError):
        compare("sort", {"case": never}, metrics=metrics, output=tmp_path / "runs")
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("score", [True, False, [], {}, "1", 10**400, float("nan"), float("inf")])
def test_reject_non_numeric_or_nonfinite_scores(score):
    with _single() as agent:
        episode = agent.run("sort")

    def skipped(ep):
        pytest.fail("An invalid score should stop evaluation")

    with pytest.raises(ValueError, match="finite"):
        evaluate(episode, {"invalid": lambda ep: score, "later": skipped})
    with pytest.raises(ValueError, match="finite"):
        summarize_metrics([{"metrics": {"invalid": score}}])


@pytest.mark.parametrize("bad", [True, 0, None, ["score"], {"": 1}, {"bad": False}])
def test_reject_invalid_scores_in_recordings(tmp_path, bad):
    with _single() as agent:
        data = agent.run("sort").as_dict()
    data["summary"]["metrics"] = bad
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ContractError):
        Episode.load(path)


def test_summarize_mixed_rows_and_keep_missing():
    rows = [
        {},
        {"metrics": {"x": 0, "y": None}},
        {"metrics": {"x": None}},
        {"metrics": {"x": 3.5}},
    ]
    assert summarize_metrics(iter(rows)) == {
        "x": {"mean": 1.75, "count": 2},
        "y": {"mean": None, "count": 0},
    }
    assert summarize_metrics([]) == {}


def test_paired_deltas_use_only_shared_measurements(tmp_path):
    def selective(ep):
        if ep.model_calls == 6 and ep.seed == 7:
            return None
        return ep.model_calls + ep.seed

    result = compare(
        "sort",
        {"single": _single, "chunked": _chunked},
        seeds=[2, 7],
        metrics={"selective": selective, "absent": lambda ep: None},
        output=tmp_path,
    )
    baseline, chunked = result.summary()
    assert baseline["metrics"]["selective"] == {"count": 1, "mean": 8, "paired": 1, "delta": 0}
    assert chunked["metrics"]["selective"] == {"count": 2, "mean": 6.5, "paired": 1, "delta": -4}
    assert chunked["metrics"]["absent"] == {"count": 0, "mean": None, "paired": 0, "delta": None}
    data = json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))
    assert data["summary"] == result.summary()
    for row in data["rows"]:
        assert row["metrics"] == Episode.load(tmp_path / row["trace"]).metrics


def test_metric_failure_keeps_unmodified_raw_episode(tmp_path):
    def broken(ep):
        ep.initial.state.clear()
        raise RuntimeError("sensitive user exception")

    with pytest.raises(RuntimeError, match="sensitive"):
        compare("sort", {"single": _single}, seeds=[7], metrics={"bad": broken}, output=tmp_path)
    trace = tmp_path / "case-01-seed-7.json"
    episode = Episode.load(trace)
    assert episode.success and episode.metrics is None
    assert episode.initial.state["blocks"] and "sensitive" not in trace.read_text(encoding="utf-8")
    assert not (tmp_path / "comparison.json").exists()


def test_unscored_comparison_retains_old_schema():
    result = compare("sort", {"single": _single}, seeds=[2], metrics={})
    assert "metrics" not in result.rows[0] and "metrics" not in result.summary()[0]


def _workflow():
    return {
        "model": {"provider": "demo"},
        "harness": {"type": "chunked", "chunk": 3},
        "environment": {"backend": "tabletop"},
        "evaluation": {"seeds": [2, 7], "metrics": ["action_switches", "custom"]},
    }


def test_workflow_scores_selected_metrics_before_saving(tmp_path):
    def unused(ep):
        pytest.fail("A registered function outside the selection should never run")

    metrics = {"custom": lambda ep: 0 if ep.seed == 2 else None, "unused": unused}
    rows = run_workflow(_workflow(), output=tmp_path, metrics=metrics)
    assert rows[0]["metrics"] == {"custom": 0, "action_switches": 5}
    assert rows[1]["metrics"] == {"custom": None, "action_switches": 5}
    for row in rows:
        saved = Episode.load(tmp_path / f"seed-{row['seed']}.json")
        assert saved.summary() == row
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["episodes"] == rows
    assert summary["metrics"] == {
        "custom": {"count": 1, "mean": 0},
        "action_switches": {"count": 2, "mean": 5},
    }


def test_workflow_score_failure_preserves_raw_episode(tmp_path):
    with pytest.raises(ValueError, match="finite"):
        run_workflow(_workflow(), output=tmp_path, metrics={"custom": lambda ep: float("nan")})
    saved = Episode.load(tmp_path / "seed-2.json")
    assert saved.metrics is None and len(saved.steps) == 6
    assert not (tmp_path / "seed-7.json").exists()
    assert not (tmp_path / "summary.json").exists()


def test_workflow_missing_metric_binding_stops_before_inference(monkeypatch):
    def never(*args):
        pytest.fail("Missing bindings must be detected before model calls")

    monkeypatch.setattr(DemoPolicy, "propose", never)
    with pytest.raises(ValueError, match="custom"):
        run_workflow(_workflow())
    with pytest.raises(ValueError, match="distinct"):
        run_workflow(_workflow(), metrics=BUILTIN_METRICS)


def test_cli_score_selected_and_default_metrics_offline(tmp_path, capsys, monkeypatch):
    first, second = tmp_path / "full.json", tmp_path / "limited.json"
    with _single() as agent:
        agent.run("sort", seed=2).save(first)
        agent.run("sort", seed=7, max_calls=0).save(second)
    before = first.read_bytes(), second.read_bytes()

    def never(*args, **kwargs):
        pytest.fail("Scoring a saved trace must never rerun the episode")

    monkeypatch.setattr(Agent, "run", never)
    assert main(["score", str(first), str(second), "--metrics", "calls_per_step"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["episodes"] == [
        {"trace": str(first), "seed": 2, "metrics": {"calls_per_step": 1}},
        {"trace": str(second), "seed": 7, "metrics": {"calls_per_step": None}},
    ]
    assert report["metrics"] == {"calls_per_step": {"count": 1, "mean": 1}}
    assert main(["score", str(first)]) == 0
    assert set(json.loads(capsys.readouterr().out)["metrics"]) == set(BUILTIN_METRICS)
    assert before == (first.read_bytes(), second.read_bytes())


def test_cli_score_invalid_trace_or_metric(tmp_path, capsys):
    path = tmp_path / "invalid.json"
    path.write_text("{}", encoding="utf-8")
    for args in ([], ["--metrics", "unknown"]):
        with pytest.raises(SystemExit) as exc:
            main(["score", str(path), *args])
        assert exc.value.code != 0
        assert not capsys.readouterr().out
