"""One-variable comparisons must be distinguishable in portable recorded evidence."""

import json
import subprocess
import sys
from pathlib import Path

from robochord import Action, Episode


def test_six_design_choices(tmp_path):
    script = Path(__file__).resolve().parents[1] / "examples" / "freedom.py"
    out = tmp_path / "paired trials"
    subprocess.run([sys.executable, script, "--out", out], cwd=tmp_path, check=True)
    scores = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    assert set(scores) == {
        "baseline",
        "model",
        "architecture",
        "harness",
        "embodiment",
        "simulation",
    }
    traces = {name: Episode.load(out / f"{name}.json") for name in scores}
    base = traces["baseline"]
    original = [s.action for s in base.steps]
    assert original[0] == Action("pick", {"block": "mint"})
    assert len(base.steps) == len(base.decisions) == base.model_calls == 6
    for name, ep in traces.items():
        assert ep.success and ep.seed == 7 and ep.max_calls == ep.max_steps == 8
        assert ep.metrics is None  # Offline scoring keeps the original trace unchanged.
        assert (out / f"{name}.html").is_file()
        if name != "embodiment":
            assert ep.initial == base.initial
        assert scores[name]["calls"] == ep.model_calls
        assert scores[name]["decisions"] == len(ep.decisions)
        assert scores[name]["steps"] == len(ep.steps)
    assert traces["model"].steps[0].action == Action("pick", {"block": "indigo"})
    assert scores["model"]["first_mint_pick"] == 5

    # Same actions and call count, different opportunities to process feedback.
    branch, batch = traces["architecture"], traces["harness"]
    assert [s.action for s in branch.steps] == [s.action for s in batch.steps] == original
    assert branch.model_calls == batch.model_calls == 3
    assert [d.path for d in branch.decisions] == [("route", "propose"), ("route", "release")] * 3
    assert [d.model_calls for d in branch.decisions] == [1, 0] * 3
    assert [d.proposed for d in batch.decisions] == [2] * 3

    mapped = traces["embodiment"]
    assert mapped.steps[0].action == Action("pick", {"block": "coral"})
    assert [s.native_action for s in mapped.steps] == original
    assert scores["embodiment"]["first_mint_pick"] == scores["baseline"]["first_mint_pick"] == 1
    missed = traces["simulation"]
    assert missed.steps[0].observation.state["held"] is None
    assert [s.action for s in missed.steps] == [original[0], *original]
    assert scores["simulation"]["first_mint_pick"] == 2
