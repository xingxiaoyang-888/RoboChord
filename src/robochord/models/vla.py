"""Adapt loaded VLA policies to native control actions without loading their frameworks."""

from __future__ import annotations

import io
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any

from ..contracts import Action, ContractError, Request, State
from ..validation import positive

Encoder = Callable[[Request], State]
Mapper = Callable[[list[float], Request], Sequence[float]]
Predict = Callable[[Request], Any]


def rgb_frame(request: Request) -> Any:
    """Decode the current observation to a detached PIL RGB image."""
    image = request.turn.observation.image
    if image is None:
        raise ContractError("This policy needs a camera observation. Enable RGB.")
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("Install Pillow to decode camera observations") from exc
    try:
        with Image.open(io.BytesIO(image), formats=["JPEG"]) as frame:
            return frame.convert("RGB")
    except OSError as exc:
        raise ContractError("Expected a valid JPEG camera observation") from exc


def _method(obj: Any, name: str) -> Callable[..., Any]:
    method = getattr(obj, name, None)
    if not callable(method):
        raise TypeError(f"Expected a policy with {name}()")
    return method


def _sequence(value: Any) -> Sequence[Any]:
    # Keep PyTorch, NumPy and JAX optional. Never flatten an unknown batch.
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)) or not value:
        raise ContractError("Expected a non-empty action vector or chunk")
    return value


def _vector(row: Any) -> list[float]:
    values = _sequence(row)
    if any(isinstance(x, bool) or not isinstance(x, Real) for x in values):
        raise ContractError("Action values must be real numbers")
    try:
        native = [float(x) for x in values]
    except OverflowError as exc:
        raise ContractError("Action values must be finite") from exc
    if not all(math.isfinite(x) for x in native):
        raise ContractError("Action values must be finite")
    return native


def _chunk(raw: Any) -> list[list[float]]:
    rows = [_vector(row) for row in _sequence(raw)]
    if any(len(row) != len(rows[0]) for row in rows):
        raise ContractError("Inconsistent action widths within a chunk")
    return rows


def _single_batch(value: Any) -> Any:
    # Preserve upstream tensors until postprocessing has run.
    try:
        if len(value) == 1 and not isinstance(value, (str, bytes, Mapping)):
            return value[0]
    except (TypeError, IndexError):
        pass
    raise ContractError("Expected exactly one policy batch with shape [1, T, D]")


def _openvla(
    policy: Any,
    *,
    processor: Callable[..., Any],
    unnorm_key: str,
    device: Any = None,
    dtype: Any = None,
) -> Predict:
    predict = _method(policy, "predict_action")
    if not callable(processor) or not isinstance(unnorm_key, str) or not unnorm_key.strip():
        raise ValueError("OpenVLA requires a processor and dataset unnorm_key")
    if device is None:
        device = getattr(policy, "device", None)
    if dtype is None:
        dtype = getattr(policy, "dtype", None)

    def run(request: Request) -> Any:
        task = request.turn.task.strip().rstrip(".?")
        prompt = f"In: What action should the robot take to {task}?\nOut:"
        inputs = processor(prompt, rgb_frame(request))
        if device is not None:
            inputs = inputs.to(device, **({"dtype": dtype} if dtype is not None else {}))
        return [predict(**inputs, unnorm_key=unnorm_key, do_sample=False)]

    return run


def _openpi(policy: Any, *, encode: Encoder) -> Predict:
    infer = _method(policy, "infer")

    def run(request: Request) -> Any:
        inputs = dict(encode(request))
        inputs.setdefault("prompt", request.turn.task)
        reply = infer(inputs)
        if not isinstance(reply, Mapping) or "actions" not in reply:
            raise ContractError("OpenPI must return a mapping containing actions")
        return reply["actions"]

    return run


def _smolvla(
    policy: Any,
    *,
    encode: Encoder,
    preprocessor: Callable[[State], Any],
    postprocessor: Callable[[Any], Any],
) -> Predict:
    predict = _method(policy, "predict_action_chunk")
    reset = _method(policy, "reset")
    if not callable(preprocessor) or not callable(postprocessor):
        raise TypeError("SmolVLA requires both LeRobot processor pipelines")

    def run(request: Request) -> Any:
        if not request.turn.history:
            reset()
        inputs = dict(encode(request))
        inputs.setdefault("task", request.turn.task)
        # Ask for a fresh chunk, bypassing select_action's internal replay queue.
        actions = predict(preprocessor(inputs))
        return postprocessor(_single_batch(actions))

    return run


def _gr00t(policy: Any, *, encode: Encoder, action_keys: Sequence[str]) -> Predict:
    get_action = _method(policy, "get_action")
    if (
        not isinstance(action_keys, Sequence)
        or isinstance(action_keys, str)
        or not action_keys
        or any(not isinstance(k, str) or not k for k in action_keys)
        or len(set(action_keys)) != len(action_keys)
    ):
        raise ValueError("Specify a unique, ordered sequence of GR00T action keys")
    keys = tuple(action_keys)

    def run(request: Request) -> Any:
        if not request.turn.history and callable(getattr(policy, "reset", None)):
            policy.reset()
        reply = get_action(encode(request))
        if not isinstance(reply, tuple) or len(reply) != 2 or not isinstance(reply[0], Mapping):
            raise ContractError("GR00T must return (action dictionary, info)")
        groups = reply[0]
        if set(groups) != set(keys):
            raise ContractError("GR00T output groups do not match action_keys")
        chunks = [_chunk(_single_batch(groups[key])) for key in keys]
        if any(len(part) != len(chunks[0]) for part in chunks):
            raise ContractError("GR00T groups must share an action horizon")
        return [[v for group in row for v in group] for row in zip(*chunks, strict=True)]

    return run


def _octo(
    policy: Any,
    *,
    encode: Encoder,
    next_rng: Callable[[], Any],
    statistics: Mapping[str, Any],
) -> Predict:
    tasks = _method(policy, "create_tasks")
    sample = _method(policy, "sample_actions")
    if (
        not callable(next_rng)
        or not isinstance(statistics, Mapping)
        or not {"mean", "std"} <= statistics.keys()
    ):
        raise ValueError("Octo requires a key generator and action statistics with mean and std")

    def run(request: Request) -> Any:
        inputs = encode(request)
        if "timestep_pad_mask" not in inputs:
            raise ContractError("Octo observations need a timestep_pad_mask")
        batch = sample(
            inputs,
            tasks(texts=[request.turn.task]),
            rng=next_rng(),
            unnormalization_statistics=statistics,
        )
        return _single_batch(batch)

    return run


_BUILDERS: dict[str, Callable[..., Predict]] = {
    "openvla": _openvla,
    "openpi": _openpi,
    "smolvla": _smolvla,
    "gr00t": _gr00t,
    "octo": _octo,
}
VLA_FAMILIES = tuple(_BUILDERS)


@dataclass(frozen=True)
class VLAModel:
    """A single-episode adapter around a policy owned by the caller."""

    label: str
    _predict: Predict
    _map_action: Mapper | None

    def propose(self, request: Request) -> list[Action]:
        positive(request.max_actions, "max_actions")
        positive(request.turn.remaining, "remaining")
        if not any(tool.name == "control" for tool in request.turn.tools):
            raise ContractError("VLA adapters require a control(values) tool")
        horizon = min(request.max_actions, request.turn.remaining)
        rows = _chunk(self._predict(request))[:horizon]
        if self._map_action is not None:
            rows = _chunk([self._map_action(row, request) for row in rows])
        return [Action("control", {"values": row}) for row in rows]


def make_vla(
    family: str,
    policy: Any,
    *,
    map_action: Mapper | None = None,
    label: str | None = None,
    **options: Any,
) -> VLAModel:
    """Bind an upstream policy and its checkpoint-specific input and output transforms.

    See docs/vla.md for each family's required options. Supply a fresh adapter per
    episode and a map_action when the policy and simulator actions differ.
    """
    if family not in _BUILDERS:
        raise ValueError(f"Unknown VLA family. Choose from {', '.join(VLA_FAMILIES)}")
    if label is not None and (not isinstance(label, str) or not label.strip()):
        raise ValueError("Use a non-empty checkpoint label")
    if map_action is not None and not callable(map_action):
        raise TypeError("map_action must be a callable")
    if family != "openvla" and not callable(options.get("encode")):
        raise TypeError(f"{family} requires an encode(request) callable")
    return VLAModel(label or family, _BUILDERS[family](policy, **options), map_action)
