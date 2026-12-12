"""Workflow validation stays offline. Optional tests verify real contacts and final poses."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from robochord import (
    Action,
    ContractError,
    build_agent,
    load_workflow,
    run_workflow,
    validate_workflow,
)
from robochord.assets.library import library
from robochord.assets.scenes import TEMPLATES, scene_spec, scene_xml
from robochord.cli import main

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def workflow(scene):
    return {
        "model": {"provider": "demo"},
        "harness": {"type": "stepwise"},
        "environment": {"backend": "scene", "scene": scene},
    }


def test_editable_workflow_export(tmp_path, capsys):
    assert main(["assets", "--library", "--export", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == library()
    for template in TEMPLATES:
        config = tmp_path / "workflows" / f"{template}.yaml"
        assert load_workflow(config)["environment"]["scene"] == scene_spec(template)
        assert main(["workflow", str(config), "--check"]) == 0
    assert main(["assets", "--library"]) == 0
    assert "gantry" in capsys.readouterr().out


@pytest.mark.parametrize(
    "scene",
    [
        "../../sort",
        None,
        [],
        {},
        {"stage": "missing"},
        {"stage": "office", "task": {}},
        dict(scene_spec("push"), robot="fetch"),
        dict(scene_spec("push"), camera="other"),
        dict(scene_spec("push"), surface="air"),
        dict(scene_spec("push"), extra=3),
        dict(scene_spec("push"), task={"type": "insert", "targets": {"disk": [0, 0]}}),
        dict(scene_spec("stack"), task={"type": "stack", "item": "parcel", "support": "parcel"}),
        dict(scene_spec("drawer"), task={"type": "actuate", "fixture": "desk", "fraction": True}),
        dict(scene_spec("push"), objects=scene_spec("push")["objects"] * 2),
        dict(
            scene_spec("push"),
            objects=[{"name": "disk", "asset": "cube", "xy": [0, 0], "mass": -1}],
        ),
        dict(scene_spec("push"), objects=[{"name": "disk", "asset": "cube", "xy": [0, 1]}]),
    ],
)
def test_bad_scene_rejected_offline(scene):
    with pytest.raises(ValueError):
        validate_workflow(workflow(scene))


def test_local_policy_for_external_robot(monkeypatch):
    monkeypatch.delenv("ROBOCHORD_MENAGERIE", raising=False)
    config = workflow(dict(scene_spec("push"), robot="ur5e"))
    with pytest.raises(ValueError, match="demo requires"):
        validate_workflow(config)
    config["model"] = {"provider": "local", "name": "mine"}
    validate_workflow(config)


def test_material_mass_and_yaw_are_not_visual_only():
    spec = scene_spec("pick-place")
    spec["surface"] = "ice"
    spec["objects"][0].update(material="rubber", mass=0.16, yaw=1.2)
    doc = ET.fromstring(scene_xml(spec))
    assert float(doc.find(".//geom[@name='table']").get("friction").split()[0]) < 0.1
    body = doc.find(".//body[@name='tin']")
    assert body.get("euler") == "0 0 1.2"
    assert float(body.find("inertial").get("mass")) == 0.16
    assert float(body.findall("geom")[-1].get("friction").split()[0]) > 1
    assert "mass" not in scene_spec("pick-place")["objects"][0]


@pytest.mark.sim
@pytest.mark.parametrize("template", TEMPLATES)
def test_scene_rollout(template):
    pytest.importorskip("mujoco")
    with build_agent(workflow(template)) as agent:
        episode = agent.run("Run the template", seed=7)
        assert episode.success
        initial = episode.initial.state
        states = [s.observation.state for s in episode.steps]
        assert agent.env.reset(seed=7).state == initial
        assert initial["scene"] == scene_spec(template)
        assert states[-1]["time"] == pytest.approx(0.25 * len(states))
        assert all(
            len(step.action.arguments["values"]) == len(initial["channels"])
            for step in episode.steps
        )
        if initial["task"]["type"] == "actuate":
            name = initial["task"]["fixture"]
            assert states[-1]["fixtures"][name]["position"] > 0
            assert states[-1]["fixtures"][name]["handle"] != initial["fixtures"][name]["handle"]
            return
        if template == "push":
            assert not states[-1]["lifted"]
            assert states[-1]["objects"]["disk"][0] - initial["objects"]["disk"][0] > 0.29
            return
        names = ["parcel"] if template == "stack" else list(initial["task"]["targets"])
        for name in names:
            assert any(
                all(
                    any(set(p) == {name, finger} for p in s["contacts"])
                    for finger in ("front", "rear")
                )
                for s in states
            )
            assert max(s["objects"][name][2] for s in states) > 0.18
            assert name in states[-1]["lifted"]
            support = "base" if template == "stack" else "world"
            assert any(set(p) == {name, support} for p in states[-1]["contacts"])


@pytest.mark.sim
def test_same_scene_different_harnesses():
    pytest.importorskip("mujoco")
    a, b = [
        run_workflow(load_workflow(CONFIGS / name))[0]
        for name in ("scene.yaml", "scene-chunked.yaml")
    ]
    assert a["success"] and b["success"]
    assert a["steps"] == b["steps"]
    assert a["model_calls"] > b["model_calls"]
    assert a["total_reward"] == pytest.approx(b["total_reward"])


@pytest.mark.sim
def test_composition_and_action_bounds():
    pytest.importorskip("mujoco")
    spec = scene_spec("stack")
    spec["fixtures"] = [{"name": "button", "asset": "switch", "xy": [0.27, 0.15]}]
    with build_agent(workflow(spec)) as agent:
        env = agent.env
        init = env.reset(seed=1)
        assert init.state["channels"][0] == "button_drive"
        with pytest.raises(ContractError):
            env.step(Action("control", {"values": [2.0] * 6}))
        ep = agent.run("Stack the cube.", seed=7)
        assert ep.success
        assert ep.steps[-1].observation.state["fixtures"]["button"]["position"] == pytest.approx(
            0, abs=0.002
        )
