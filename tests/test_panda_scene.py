"""Check the full Agent → SceneEnv path with a real Panda and a free brick."""

import subprocess
import sys
from pathlib import Path

import pytest

from robochord import Episode

pytest.importorskip("mujoco")
pytest.importorskip("gymnasium_robotics")
pytestmark = pytest.mark.sim


def test_panda_push(tmp_path):
    script = Path(__file__).resolve().parents[1] / "examples" / "panda_push.py"
    subprocess.run([sys.executable, script, "--out", tmp_path], cwd=tmp_path, check=True)
    episode = Episode.load(tmp_path / "seed-7.json")
    assert episode.success and episode.model_calls == len(episode.steps)
    assert (tmp_path / "seed-7.html").is_file()
    states = [step.observation.state for step in episode.steps]
    assert not episode.initial.state["finger_contact"]
    assert states[5]["objects"]["block"][0] == pytest.approx(0.015, abs=1e-4)
    assert any(s["finger_contact"] for s in states)
    assert all(not s["lifted"] for s in states)
    assert states[-1]["objects"]["block"][:2] == pytest.approx([0.18, 0.0], abs=0.023)
    assert states[-1]["time"] == pytest.approx(0.25 * len(states))
