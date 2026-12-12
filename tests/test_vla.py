"""Exercise upstream calling conventions without distributing checkpoints."""

import io
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from robochord import Action, Agent, Chunked, ContractError, Observation, Request, Tool, Turn
from robochord.models.vla import VLA_FAMILIES, make_vla


def request(*, horizon=2, remaining=5, jpeg=None):
    turn = Turn(
        "Reach the target.",
        Observation({"pose": [0.2]}, jpeg),
        (Tool("control", "Apply controls", {}),),
        (),
        remaining,
    )
    return Request(turn, max_actions=horizon)


def encode(req):
    return {"observation/state": req.turn.observation.state["pose"]}


def values(model, req):
    return [a.arguments["values"] for a in model.propose(req)]


def test_openpi_prompt_mapping_and_horizon():
    policy = SimpleNamespace(infer=Mock(return_value={"actions": [[0, 1], [1, 2], [2, 3]]}))
    model = make_vla(
        "openpi",
        policy,
        encode=encode,
        label="pi05-test",
        map_action=lambda row, req: [row[1] * 0.1, req.turn.observation.state["pose"][0]],
    )
    assert model.label == "pi05-test"
    assert values(model, request()) == [[0.1, 0.2], [0.2, 0.2]]
    policy.infer.assert_called_once_with(
        {"observation/state": [0.2], "prompt": "Reach the target."}
    )
    assert values(model, request(remaining=1)) == [[0.1, 0.2]]


def test_openvla_prompt_device_and_stats():
    Image = pytest.importorskip("PIL.Image")
    with io.BytesIO() as buf:
        Image.new("RGB", (8, 4)).save(buf, format="JPEG")
        req = request(jpeg=buf.getvalue())
    batch = Mock()
    batch.to.return_value = {"pixel_values": "pixels", "input_ids": "tokens"}
    processor = Mock(return_value=batch)
    policy = SimpleNamespace(
        device="cpu", dtype="float32", predict_action=Mock(return_value=[1, 2])
    )
    model = make_vla("openvla", policy, processor=processor, unnorm_key="trial")
    assert values(model, req) == [[1.0, 2.0]]
    prompt, image = processor.call_args.args
    assert prompt == "In: What action should the robot take to Reach the target?\nOut:"
    assert image.size == (8, 4) and image.mode == "RGB"
    batch.to.assert_called_once_with("cpu", dtype="float32")
    policy.predict_action.assert_called_once_with(
        pixel_values="pixels", input_ids="tokens", do_sample=False, unnorm_key="trial"
    )
    with pytest.raises(ContractError, match="JPEG"):
        model.propose(request(jpeg=b"wrong format"))
    policy.predict_action.assert_called_once()


def test_camera_required_before_openvla_inference():
    policy = SimpleNamespace(predict_action=Mock())
    model = make_vla("openvla", policy, processor=Mock(), unnorm_key="trial")
    with pytest.raises(ContractError, match="camera"):
        model.propose(request())
    policy.predict_action.assert_not_called()


def test_smolvla_processors_consume_fresh_chunk_and_reset():
    policy = SimpleNamespace(reset=Mock(), predict_action_chunk=Mock(return_value=[[[1], [2]]]))
    pre = Mock(return_value={"tokens": [5]})
    post = Mock(return_value=[[0.1], [0.2]])
    model = make_vla("smolvla", policy, encode=encode, preprocessor=pre, postprocessor=post)
    req = request()
    assert values(model, req) == [[0.1], [0.2]]
    pre.assert_called_once_with({"observation/state": [0.2], "task": req.turn.task})
    policy.predict_action_chunk.assert_called_once_with({"tokens": [5]})
    post.assert_called_once_with([[1], [2]])
    model.propose(replace(req, turn=replace(req.turn, history=(Action("control"),))))
    policy.reset.assert_called_once()
    model.propose(req)
    assert policy.reset.call_count == 2


def test_gr00t_action_groups_in_explicit_order():
    inputs = {"video": {}, "language": {"task": [["reach"]]}, "state": {}}
    prediction = {"gripper": [[[1], [-1]]], "arm": [[[1, 2], [3, 4]]]}
    policy = SimpleNamespace(get_action=Mock(return_value=(prediction, {})), reset=Mock())
    keys = ["arm", "gripper"]
    model = make_vla("gr00t", policy, encode=lambda r: inputs, action_keys=keys)
    keys.reverse()
    assert values(model, request()) == [[1, 2, 1], [3, 4, -1]]
    policy.get_action.assert_called_once_with(inputs)
    policy.reset.assert_called_once()
    prediction["arm"] = [[[1, 2]]]
    with pytest.raises(ContractError, match="horizon"):
        model.propose(request())
    prediction.pop("arm")
    with pytest.raises(ContractError, match="groups"):
        model.propose(request())


def test_octo_task_rng_and_stats():
    observations = {"image_primary": [[[1]]], "timestep_pad_mask": [[True]]}
    stats = {"mean": [0], "std": [1]}
    policy = SimpleNamespace(
        create_tasks=Mock(return_value={"tokens": [1]}),
        sample_actions=Mock(return_value=[[[1], [2]]]),
    )
    model = make_vla(
        "octo",
        policy,
        encode=lambda r: observations,
        next_rng=iter([8, 9]).__next__,
        statistics=stats,
    )
    assert values(model, request()) == [[1], [2]]
    policy.create_tasks.assert_called_once_with(texts=["Reach the target."])
    policy.sample_actions.assert_called_once_with(
        observations, {"tokens": [1]}, rng=8, unnormalization_statistics=stats
    )
    assert values(model, request(horizon=1)) == [[1]]
    assert policy.sample_actions.call_args.kwargs["rng"] == 9


@pytest.mark.parametrize("family", ["smolvla", "gr00t", "octo"])
def test_reject_multiple_environments(family):
    batch = [[[1]], [[2]]]
    if family == "smolvla":
        policy = SimpleNamespace(reset=Mock(), predict_action_chunk=Mock(return_value=batch))
        options = {"preprocessor": Mock(), "postprocessor": Mock()}
    elif family == "gr00t":
        policy = SimpleNamespace(get_action=Mock(return_value=({"arm": batch}, {})))
        options = {"action_keys": ["arm"]}
    else:
        policy = SimpleNamespace(create_tasks=Mock(), sample_actions=Mock(return_value=batch))
        options = {"next_rng": Mock(), "statistics": {"mean": [0], "std": [1]}}
    model = make_vla(family, policy, encode=lambda r: {"timestep_pad_mask": [[True]]}, **options)
    with pytest.raises(ContractError, match="one policy batch"):
        model.propose(request())


@pytest.mark.parametrize(
    "output",
    [
        None,
        [],
        {},
        {"actions": []},
        {"actions": [1]},
        {"actions": [[]]},
        {"actions": [[1], [1, 2]]},
        {"actions": [[[0.1]]]},
        {"actions": [[True]]},
        {"actions": [["0.1"]]},
        {"actions": [[0], [float("inf")]]},
        {"actions": [[float("nan")]]},
    ],
)
def test_reject_invalid_openpi_output_even_past_requested_horizon(output):
    model = make_vla("openpi", SimpleNamespace(infer=lambda _obs: output), encode=encode)
    with pytest.raises(ContractError):
        model.propose(request(horizon=1))


def test_simulator_rejects_whole_mapped_chunk_before_first_step():
    schema = {
        "type": "object",
        "properties": {"values": {"type": "array", "items": {"maximum": 1}}},
    }
    env = SimpleNamespace(
        tools=(Tool("control", "test", schema),),
        reset=lambda seed: Observation({"pose": [0]}),
        step=Mock(),
        close=Mock(),
    )
    model = make_vla(
        "openpi",
        SimpleNamespace(infer=lambda _obs: {"actions": [[0], [1]]}),
        encode=encode,
        map_action=lambda row, _req: [row[0] * 2],
    )
    with Agent(model, Chunked(2), env) as agent, pytest.raises(ContractError, match="maximum"):
        agent.run("Move")
    env.step.assert_not_called()
    env.close.assert_called_once()


def test_invalid_binding_or_tool_fails_before_inference():
    assert set(VLA_FAMILIES) == {"openvla", "openpi", "smolvla", "gr00t", "octo"}
    with pytest.raises(ValueError, match="family"):
        make_vla("other", object())
    with pytest.raises(TypeError, match="encode"):
        make_vla("openpi", object())
    with pytest.raises(TypeError, match="infer"):
        make_vla("openpi", object(), encode=encode)
    with pytest.raises(ValueError, match="unique"):
        make_vla("gr00t", Mock(), encode=encode, action_keys=["arm", "arm"])
    with pytest.raises(ValueError, match="ordered"):
        make_vla("gr00t", Mock(), encode=encode, action_keys={"arm", "gripper"})
    policy = SimpleNamespace(infer=Mock())
    model = make_vla("openpi", policy, encode=encode)
    with pytest.raises(ContractError, match="control"):
        model.propose(Request(replace(request().turn, tools=())))
    policy.infer.assert_not_called()
