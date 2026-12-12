"""Bridge any local policy returning native control vectors, using FetchReach as a test."""

from collections.abc import Callable, Sequence

from robochord import Action, Agent, Chunked, Observation, Request
from robochord.envs import GymRobot

Policy = Callable[[Observation, str, int], Sequence[Sequence[float]]]


class VectorPolicy:
    def __init__(self, infer: Policy):
        self.infer = infer

    def propose(self, request: Request) -> list[Action]:
        turn = request.turn
        vectors = self.infer(turn.observation, turn.task, request.max_actions)
        return [Action("control", {"values": [float(v) for v in row]}) for row in vectors]


def reach(observation: Observation, task: str, horizon: int) -> list[list[float]]:
    # Replace with your policy's own preprocessing, inference and action normalization.
    obs = observation.state
    delta = [b - a for a, b in zip(obs["gripper_xyz"], obs["desired_goal"], strict=True)]
    xyz = [min(1.0, max(-1.0, x / (0.05 * horizon))) for x in delta]
    return [[*xyz, 0.0] for _ in range(horizon)]


if __name__ == "__main__":
    robot = GymRobot("reach")
    with Agent(VectorPolicy(reach), Chunked(3), robot) as agent:
        print(agent.run(robot.task).summary())
