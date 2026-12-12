"""Exercise contact dynamics and the recorded agent trace without an OpenGL context."""

import math
import subprocess
import sys
from pathlib import Path

import pytest

from robochord import Episode

pytest.importorskip("mujoco")
pytestmark = pytest.mark.sim
SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "push_object.py"


@pytest.mark.parametrize("name", ["apple", "pear", "soda-can", "carton", "waffle"])
def test_push_object(name, tmp_path):
    subprocess.run(
        [sys.executable, SCRIPT, "--object", name, "--out", tmp_path],
        cwd=tmp_path,
        check=True,
    )
    episode = Episode.load(tmp_path / "seed-7.json")
    assert (tmp_path / "seed-7.html").is_file()
    assert episode.seed == 7 and episode.success
    assert episode.initial.state["object"] == name
    assert episode.initial.image is None
    assert episode.model_calls == len(episode.steps)

    states = [step.observation.state for step in episode.steps]
    # The paddle first moves freely, then contacts the object and stays behind it.
    assert states[0]["paddle_x"] > episode.initial.state["paddle_x"]
    assert not states[0]["contact"]
    assert math.dist(states[0]["achieved_goal"], [0, 0]) < 0.001
    assert any(state["contact"] for state in states)
    assert all(state["paddle_x"] + 0.01 < state["achieved_goal"][0] for state in states)
    assert math.dist(states[-1]["achieved_goal"], [0.2, 0]) <= 0.03
