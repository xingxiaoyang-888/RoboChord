"""Waypoint baseline for the tabletop templates. No simulator access or object teleports."""

from __future__ import annotations

import math

from ..contracts import Action, Request, State


class ScenePolicy:
    """Plan from the initial observation, then replay bounded Cartesian setpoints."""

    def __init__(self) -> None:
        self.plan: list[Action] = []

    def propose(self, request: Request) -> list[Action]:
        step = len(request.turn.history)
        if not step or not self.plan:
            self.plan = _plan(request.turn.observation.state)
        return self.plan[step : step + request.max_actions] or [self.plan[-1]]


def _plan(state: State) -> list[Action]:
    task = state["task"]
    kind = task["type"]
    names, limits, values = state["channels"], state["ranges"], state["targets"].copy()
    result: list[Action] = []

    def send() -> None:
        normalized = [2 * (v - a) / (b - a) - 1 for v, (a, b) in zip(values, limits, strict=True)]
        result.append(Action("control", {"values": [min(1.0, max(-1.0, v)) for v in normalized]}))

    if kind == "actuate":
        idx = names.index(task["fixture"] + "_drive")
        values[idx] = task["fraction"] * limits[idx][1]
        send()
        return result

    channels = [names.index(key) for key in ("gantry_x", "gantry_y", "gantry_z", "front", "rear")]

    def move(x: float, y: float, z: float, opening: float) -> None:
        initial = [values[i] for i in channels]
        final = [x, y, z, opening, opening]
        count = max(1, math.ceil(math.dist(initial[:3], final[:3]) / 0.095))
        for k in range(1, count + 1):
            for idx, a, b in zip(channels, initial, final, strict=True):
                values[idx] = a + (b - a) * k / count
            send()

    sizes, positions = state["sizes"], state["objects"]
    targets = task.get("targets", {})
    if kind == "stack":
        targets = {task["item"]: positions[task["support"]][:2]}
    for name, (tx, ty) in targets.items():
        x, y, _ = positions[name]
        width, depth, height = sizes[name]
        grip_z = max(0.019, height / 2)
        if kind == "push":
            if abs(ty - y) > 1e-5:
                raise ValueError("Demo pushes along X. Use a custom policy for other directions.")
            dx = math.copysign(width / 2 + 0.019, tx - x)
            start = x - dx - math.copysign(0.027, dx)
            move(start, y, 0.19, 0.001)
            move(start, y, 0.02, 0.001)
            move(tx - dx, y, 0.02, 0.001)
            continue
        # With position control the small compression creates the gripping force.
        pinch = max(0, depth / 2 - 0.004)
        drop = grip_z + (sizes[task["support"]][2] if kind == "stack" else 0)
        move(x, y, 0.21, 0.055)
        move(x, y, grip_z, 0.055)
        move(x, y, grip_z, pinch)
        move(x, y, 0.21, pinch)
        move(tx, ty, 0.21, pinch)
        move(tx, ty, drop + 0.002, pinch)
        move(tx, ty, drop + 0.002, 0.055)
        move(tx, ty, 0.21, 0.055)
    return result
