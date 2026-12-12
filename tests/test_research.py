"""Exercise real user files outside the checkout with the installed SDK."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from robochord import ContractError, Episode, load_workflow, run_workflow
from robochord.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_create_run_and_edit_starter(tmp_path):
    project = tmp_path / "my experiment"
    assert main(["init", str(project)]) == 0
    assert {"agent.py", "workflow.yaml", "README.md", ".gitignore"} == {
        p.name for p in project.iterdir()
    }
    script = project / "agent.py"
    subprocess.run([sys.executable, script], cwd=project, check=True)
    first = Episode.load(project / "runs/first/seed-7.json")
    assert first.metrics == {"calls_per_step": 0.5, "holding_steps": 3}
    assert first.steps[0].action.arguments["block"] == "coral"
    assert first.decisions[0].path == ("inspect", "choose", "pick")
    assert first.decisions[1].path == ("inspect", "release")
    code = script.read_text(encoding="utf-8").replace("return min(", "return max(")
    script.write_text(code, encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["init", str(project)])
    assert script.read_text(encoding="utf-8") == code
    subprocess.run([sys.executable, script, "--out", "reverse"], cwd=project, check=True)
    second = Episode.load(project / "reverse/seed-7.json")
    assert second.steps[0].action.arguments["block"] == "mint"
    assert first.metrics == second.metrics


@pytest.mark.parametrize(
    "options, order, plans",
    [
        ([], ["coral", "indigo", "mint"], 2),
        (["--reverse"], ["mint", "indigo", "coral"], 1),
    ],
)
def test_readme_policy_selection(tmp_path, options, order, plans):
    script = ROOT / "examples" / "compose.py"
    subprocess.run([sys.executable, script, *options, "--out", tmp_path], cwd=tmp_path, check=True)
    episode = Episode.load(tmp_path / "seed-7.json")
    assert episode.initial.state["blocks"] == ["mint", "coral", "indigo"]
    assert episode.decisions[0].path.count("planner") == plans
    assert episode.decisions[0].calls == ("first", "last")
    assert episode.decisions[1].path == ("memory", "controller")
    assert episode.steps[-1].observation.state["sorted"] == order
    assert (tmp_path / "seed-7.html").is_file()


def test_research_lab_two_architectures(tmp_path):
    subprocess.run(
        [sys.executable, ROOT / "examples" / "lab.py", "--out", tmp_path], cwd=tmp_path, check=True
    )
    for seed, target in [(2, 6), (7, 7)]:
        graph = Episode.load(tmp_path / f"lookahead/seed-{seed}.json")
        direct = Episode.load(tmp_path / f"single/seed-{seed}.json")
        assert graph.initial == direct.initial
        assert graph.steps[-1].observation == direct.steps[-1].observation
        assert graph.metrics == {"calls_per_step": 3, "motor_travel": target}
        assert direct.metrics == {"calls_per_step": 1, "motor_travel": target}
        assert all(s.observation.state["marker"] is None for s in graph.steps)
        assert len(graph.steps) == (target + 1) // 2
        assert len(direct.steps) == target
        for i, decision in enumerate(graph.decisions):
            assert decision.calls == ("fast", "slow", "dynamics")
            assert ("remember" in decision.path) == (i == 0)
            assert decision.path[-1] == "select"
        assert all(d.calls == ("slow",) and not d.path for d in direct.decisions)
        assert all(
            s.action.arguments["delta"] == -s.native_action.arguments["delta"] for s in graph.steps
        )


@pytest.mark.parametrize(
    "path, bad",
    [
        (("decisions", 0, "path"), "one"),
        (("decisions", 0, "path"), ["<bad>"]),
        (("decisions", 0, "calls"), ["one", "two"]),
        (("steps", 0, "native_action"), {"name": "bad", "arguments": 3}),
        (("summary", "metrics"), {"bad": True}),
        (("summary", "metrics"), [1]),
    ],
)
def test_reader_rejects_malformed_extensions(tmp_path, path, bad):
    cfg = load_workflow(ROOT / "configs" / "graph.yaml")
    run_workflow(cfg, output=tmp_path)
    file = tmp_path / "seed-2.json"
    data = json.loads(file.read_text(encoding="utf-8"))
    parent = data
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = bad
    file.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ContractError):
        Episode.load(file)


def test_template_escapes_metric_names(tmp_path):
    cfg = load_workflow(ROOT / "configs" / "graph.yaml")
    name = "</script><i>用户指标</i>"
    cfg["evaluation"]["metrics"] = [name]
    run_workflow(cfg, metrics={name: lambda trace: 7}, output=tmp_path)
    assert Episode.load(tmp_path / "seed-2.json").metrics == {name: 7}
    assert name not in (tmp_path / "seed-2.html").read_text(encoding="utf-8")
