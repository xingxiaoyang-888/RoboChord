"""The Linux simulation CI installs the optional Bullet wheel."""

import pytest

from robochord import (
    Action,
    Agent,
    Chunked,
    ContractError,
    GoalPlanner,
    ReachControl,
    ReachPolicy,
    Stepwise,
    System210,
    SystemModels,
)
from robochord.embodiment import EmbodiedEnv, ReachEmbodiment
from robochord.envs.bullet import PandaReach
from robochord.models import DemoPolicy

pytest.importorskip("pybullet")


def test_two_clients_and_rendering():
    with (
        Agent(DemoPolicy(), Chunked(3), PandaReach(rgb=True)) as camera,
        Agent(DemoPolicy(), Chunked(3), PandaReach()) as plain,
    ):
        for seed in [2, 7]:
            a, b = camera.run(PandaReach.task, seed=seed), plain.run(PandaReach.task, seed=seed)
            assert a.initial.image.startswith(b"\xff\xd8") and b.initial.image is None
            assert a.success and b.success
            assert a.initial.state == b.initial.state
            assert [s.observation.state for s in a.steps] == [s.observation.state for s in b.steps]


def test_system210_panda_tracks_between_policy_updates():
    models = SystemModels(policy=ReachPolicy(), planner=GoalPlanner())
    harness = System210(ReachControl(gain=0.3), control_hz=10, policy_hz=5, planner_hz=2)
    with Agent(models, harness, PandaReach()) as agent:
        run = agent.run(PandaReach.task, seed=2)
    assert run.success
    assert [d.roles for d in run.decisions[:6]] == [
        ("system2", "system1"),
        (),
        ("system1",),
        (),
        ("system1",),
        ("system2",),
    ]
    first, held = (d.system for d in run.decisions[:2])
    assert first.fresh and not held.fresh and first.target == held.target
    assert run.steps[0].action != run.steps[1].action
    assert run.steps[1].reward > run.steps[0].reward


def test_panda_reuses_stepwise_reach_policy():
    env = EmbodiedEnv(PandaReach(rgb=True), ReachEmbodiment(gain=0.3))
    with Agent(ReachPolicy(), Stepwise(), env) as agent:
        run = agent.run("Reach the target", seed=2)
    assert run.success and run.initial.image.startswith(b"\xff\xd8")
    assert set(run.initial.state) == {"gripper_xyz", "achieved_goal", "desired_goal"}
    assert run.steps[0].action == run.steps[1].action
    assert run.steps[0].native_action != run.steps[1].native_action
    assert all(s.action.name == "reach" and s.native_action.name == "control" for s in run.steps)


def test_direct_step_validation():
    env = PandaReach()
    try:
        env.reset(seed=7)
        with pytest.raises(ContractError):
            env.step(Action("control", {"values": [0, 2, 0, 0]}))
    finally:
        env.close()
    env.close()
    with pytest.raises(RuntimeError):
        env.reset(seed=2)
