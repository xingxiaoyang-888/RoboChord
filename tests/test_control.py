import math
from contextlib import closing
from copy import deepcopy
from dataclasses import replace

import pytest

from robochord import Action, ContractError, Observation, Request, Turn
from robochord.control import NativeControl, ReachControl, ReachPolicy
from robochord.envs import GymRobot
from robochord.envs.bullet import PandaReach
from robochord.validation import ActionSpace


def _turn(**state):
    observation = Observation(
        {
            "environment": PandaReach.label,
            "gripper_xyz": [0.4, 0.1, 0.2],
            "desired_goal": [0.5, 0.0, 0.225],
            **state,
        }
    )
    return Turn(PandaReach.task, observation, PandaReach.tools, (), 10)


def test_native_actions_are_forwarded_once():
    controller = NativeControl()
    controller.reset()
    turn = _turn()
    assert controller.targets(turn.tools) == turn.tools
    action = Action("control", {"values": [1, 0, 0, 0]})
    assert controller.control(turn, action, fresh=True) == action
    with pytest.raises(ContractError, match="fresh"):
        controller.control(turn, action, fresh=False)


def test_absolute_target_tracks_latest_gripper_pose_even_after_overshoot():
    controller = ReachControl()
    turn = _turn()
    tools = controller.targets(turn.tools)
    (target,) = ReachPolicy().propose(Request(replace(turn, tools=tools)))
    ActionSpace(tools).check([target], 1)
    assert target == Action("reach", {"xyz": [0.5, 0.0, 0.225]})
    assert target.arguments["xyz"] is not turn.observation.state["desired_goal"]
    first = controller.control(turn, target, fresh=True)
    assert first.arguments["values"] == pytest.approx([1, -1, 0.4, 0])
    moved = _turn(gripper_xyz=[0.51, 0, 0.225], desired_goal=[0, 0, 0])
    next_action = controller.control(moved, target, fresh=False)
    assert next_action.arguments["values"] == pytest.approx([-0.16, 0, 0, 0])
    slower = ReachControl(gain=0.4).control(moved, target, fresh=True)
    assert slower.arguments["values"] == pytest.approx([-0.08, 0, 0, 0])


@pytest.mark.parametrize("gain", [0, -1, math.nan, math.inf, True, "0.8"])
def test_invalid_gain(gain):
    with pytest.raises(ValueError, match="gain"):
        ReachControl(gain)


def test_reach_rejects_incompatible_tools_and_tasks():
    controller = ReachControl()
    turn = _turn(environment="FetchPickAndPlace-v4")
    (native,) = deepcopy(turn.tools)
    values = native.parameters["properties"]["values"]
    values["minItems"] = values["maxItems"] = 20
    for tools in [(), (native,), turn.tools * 2]:
        with pytest.raises(ContractError, match="four-dimensional"):
            controller.targets(tools)
    with pytest.raises(ContractError, match="FetchReach"):
        controller.control(turn, Action("reach", {"xyz": [1, 2, 3]}), fresh=True)
    with pytest.raises(ContractError, match="reach target tool"):
        ReachPolicy().propose(Request(turn))
    with pytest.raises(ContractError, match="reach target"):
        controller.control(_turn(), Action("control"), fresh=True)


@pytest.mark.parametrize("bad", [None, [0, 1], [1, 2, 3, 4], [True, 0, 0], [0, math.nan, 0]])
def test_bad_coordinates_rejected_at_each_boundary(bad):
    controller = ReachControl()
    tools = controller.targets(PandaReach.tools)
    with pytest.raises(ContractError, match="desired_goal"):
        ReachPolicy().propose(Request(replace(_turn(desired_goal=bad), tools=tools)))
    target = Action("reach", {"xyz": bad})
    with pytest.raises(ContractError):
        ActionSpace(tools).check([target], 1)
    with pytest.raises(ContractError, match="xyz"):
        controller.control(_turn(), target, fresh=True)
    with pytest.raises(ContractError, match="gripper_xyz"):
        controller.control(
            _turn(gripper_xyz=bad), Action("reach", {"xyz": [0, 0, 0]}), fresh=False
        )


@pytest.mark.sim
def test_mujoco_one_target_drives_multiple_feedback_steps():
    pytest.importorskip("gymnasium_robotics")
    controller = ReachControl()
    controller.reset()
    with closing(GymRobot("reach")) as env:
        turn = Turn(env.task, env.reset(seed=7), env.tools, (), 10)
        planning = replace(turn, tools=controller.targets(env.tools))
        (target,) = ReachPolicy().propose(Request(planning))
        goal = target.arguments["xyz"]
        distances = [math.dist(turn.observation.state["gripper_xyz"], goal)]
        for tick in range(turn.remaining):
            action = controller.control(turn, target, fresh=tick == 0)
            result = env.step(action)
            distances.append(math.dist(result.observation.state["gripper_xyz"], goal))
            turn = replace(
                turn,
                observation=result.observation,
                history=(*turn.history, action),
                remaining=turn.remaining - 1,
            )
            if result.success or result.terminated or result.truncated:
                break
        assert result.success
        assert len(turn.history) > 1 and turn.history[0] != turn.history[-1]
        assert distances[-1] < distances[1] < distances[0]
