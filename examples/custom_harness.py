"""Let a model choose the next block. Use a rule for the deterministic place step."""

from collections.abc import Sequence

from robochord import Action, Agent, Model, Request, Turn
from robochord.envs import Tabletop
from robochord.models import DemoPolicy


class PlaceByColor:
    def decide(self, turn: Turn, model: Model) -> Sequence[Action]:
        held = turn.observation.state["held"]
        if held:
            return [Action("place", {"bin": held})]
        return model.propose(Request(turn, instruction="Pick one of the remaining blocks."))


if __name__ == "__main__":
    with Agent(DemoPolicy(), PlaceByColor(), Tabletop()) as agent:
        run = agent.run(Tabletop.task)
    print(run.summary())
    run.report("runs/place-by-color.html")
