"""The Linux simulation CI installs the optional Bullet wheel."""

import pytest

from robochord import Action, Agent, Chunked, ContractError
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
