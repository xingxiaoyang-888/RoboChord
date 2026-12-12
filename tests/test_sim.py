import math

import pytest

from robochord import Action, Agent, Chunked, ContractError, Stepwise
from robochord.envs import GymRobot
from robochord.models import DemoPolicy, ZeroPolicy

pytest.importorskip("gymnasium_robotics")
pytestmark = pytest.mark.sim


@pytest.mark.parametrize("preset", ["reach", "pick"])
@pytest.mark.parametrize("harness", [Stepwise(), Chunked(4)])
def test_fetch(preset, harness):
    env = GymRobot(preset)
    with Agent(DemoPolicy(), harness, env) as agent:
        run = agent.run(env.task, seed=2)
    assert run.success and run.stop == "success"
    assert run.initial.image is None
    assert all(len(s.action.arguments["values"]) == 4 for s in run.steps)
    if preset == "pick":
        assert (
            max(s.observation.state["block_xyz"][2] for s in run.steps)
            > run.initial.state["block_xyz"][2] + 0.05
        )


def test_shadow_hand():
    from robochord.models.hand import HandReachPolicy

    env = GymRobot("hand")
    with Agent(HandReachPolicy(), Stepwise(), env) as agent:
        ep = agent.run(env.task, seed=7)
    assert ep.success and len(ep.steps) > 1
    assert len(ep.steps[0].action.arguments["values"]) == 20


def test_humanoid_preserves_unknown_success():
    env = GymRobot("humanoid")
    with Agent(ZeroPolicy(), Chunked(4), env) as agent:
        run = agent.run(env.task, seed=1, max_steps=5)
    assert run.success is None and len(run.steps) == 5 and math.isfinite(run.total_reward)
    assert len(run.steps[0].action.arguments["values"]) == 17


@pytest.mark.parametrize("values", [[0, 0, 0], [2, 0, 0, 0], [0, 0, 0, float("inf")]])
def test_bad_controls_rejected(values):
    class OutOfRange:
        def propose(self, request):
            return [Action("control", {"values": values})]

    with Agent(OutOfRange(), Stepwise(), GymRobot("reach")) as agent, pytest.raises(ContractError):
        agent.run("Move")


def test_reject_non_box_env():
    with pytest.raises(ValueError, match="Box"):
        GymRobot("CartPole-v1")
