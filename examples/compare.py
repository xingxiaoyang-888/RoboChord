"""A controlled offline swap. All four runs see the same environment and seed."""

from robochord import Action, Agent, Chunked, Request, Stepwise
from robochord.envs import Tabletop
from robochord.models import DemoPolicy


class ReverseOrder:
    """One method suffices to plug in a different proposer."""

    def propose(self, request: Request) -> list[Action]:
        obs = request.turn.observation.state
        actions = []
        if obs["held"] is not None:
            actions.append(Action("place", {"bin": obs["held"]}))
        for color in reversed(obs["blocks"]):
            actions.extend([Action("pick", {"block": color}), Action("place", {"bin": color})])
        return actions[: request.max_actions]


if __name__ == "__main__":
    print(f"{'model':16} {'harness':12} {'calls':>5} {'steps':>5}   sorted order")
    for model in (DemoPolicy(), ReverseOrder()):
        for harness in (Stepwise(), Chunked(3)):
            with Agent(model, harness, Tabletop()) as agent:
                ep = agent.run(Tabletop.task, seed=7)
            order = ep.steps[-1].observation.state["sorted"]
            print(f"{ep.model:16} {ep.harness:12} {ep.model_calls:5} {len(ep.steps):5}   {order}")
