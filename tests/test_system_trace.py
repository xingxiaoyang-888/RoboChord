"""System 2/1/0 ticks travel with decisions, including a stop before the first step."""

import json
from dataclasses import replace

import pytest

from robochord import Action, Agent, ContractError, Episode, Stepwise
from robochord.envs import Tabletop
from robochord.episode import Decision, SystemTick
from robochord.models import DemoPolicy


@pytest.fixture
def episode():
    with Agent(DemoPolicy(), Stepwise(), Tabletop()) as agent:
        run = agent.run("Sort", max_steps=2)
    target = Action("sort", {"color": "mint"})
    first = SystemTick(0, 20, "Sort mint", target, True, 1, ("plan requested", "target updated"))
    second = replace(first, tick=1, fresh=False, events=("tracking",))
    return replace(
        run,
        decisions=(
            Decision(3, 1, 0.8, roles=("system2", "system1", "system0"), system=first),
            Decision(0, 1, 0.2, system=second),
        ),
    )


def test_ticks_round_trip(episode, tmp_path):
    path = tmp_path / "episode.json"
    episode.save(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == episode.as_dict()
    assert data["schema_version"] == 1
    assert data["decisions"][1]["system"]["events"] == ["tracking"]
    assert Episode.load(path) == episode


def test_partial_tick_and_legacy_decision(episode, tmp_path):
    stop = Decision(0, 0, 0.1, system=SystemTick(0, 20, "", None, False, 0, ()))
    failed = replace(episode, decisions=(stop,), steps=(), stop="call_budget", max_calls=0)
    path = tmp_path / "stop.json"
    failed.save(path)
    assert Episode.load(path) == failed

    legacy = failed.as_dict()
    for key in ("roles", "skill", "system"):
        del legacy["decisions"][0][key]
    path.write_text(json.dumps(legacy), encoding="utf-8")
    loaded = Episode.load(path)
    assert loaded.decisions == (Decision(0, 0, 0.1),)
    assert loaded.summary() == failed.summary()
    assert "system" not in loaded.as_dict()["decisions"][0]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tick", -1),
        ("tick", False),
        ("tick", 1),
        ("frequency", 0),
        ("frequency", 1.5),
        ("goal", []),
        ("fresh", 1),
        ("buffered", -1),
        ("events", "tracking"),
        ("events", [None]),
        ("events", [" "]),
        ("target", {"name": "move", "arguments": []}),
        ("target", {"name": "move", "arguments": {"x": float("nan")}}),
    ],
)
def test_reject_malformed_ticks(episode, tmp_path, field, value):
    raw = episode.as_dict()
    raw["decisions"][0]["system"][field] = value
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ContractError):
        Episode.load(path)


def test_report_escapes_all_tick_text(episode, tmp_path):
    payload = '</script><script>alert("unsafe")</script>'
    first, second = episode.decisions
    tick = replace(
        first.system, goal=payload, target=Action("sort", {"color": payload}), events=(payload,)
    )
    run = replace(episode, decisions=(replace(first, system=tick), second))
    path = tmp_path / "tick.html"
    run.report(path)
    html = path.read_text(encoding="utf-8")
    assert payload not in html
    assert "innerHTML" not in html
    assert html.count("</script>") == 2
    serialized = html.split('id="trace" type="application/json">')[1].split("</script>")[0]
    assert json.loads(serialized) == run.as_dict(images=True)
