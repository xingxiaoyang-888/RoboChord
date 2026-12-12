"""Local vision contract tests run with injected processors and no model downloads."""

import io
import sys
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest

from robochord import Action, ContractError, Observation, Request, Turn
from robochord.envs import Tabletop
from robochord.models import vision
from robochord.models.vision import VisionPlanner
from robochord.pick import make_skills


class Processor:
    def __init__(self):
        self.tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: [ord(text[-1])])
        self.prompts = []

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        (msg,) = messages
        assert msg["role"] == "user"
        image, text = msg["content"]
        assert image == {"type": "image"} and text["type"] == "text"
        self.prompts.append(text["text"])
        return "formatted"

    def __call__(self, *, text, images, return_tensors):
        assert images == ["decoded"] and text == ["formatted"] and return_tensors == "pt"
        return SimpleNamespace(to=lambda device: {"pixel_values": device})


class Network:
    device = "cpu"

    def __init__(self, scores):
        self.scores = scores

    def eval(self):
        return self

    def __call__(self, *, pixel_values, use_cache, logits_to_keep):
        assert pixel_values == "cpu" and use_cache is False and logits_to_keep == 1
        return SimpleNamespace(logits=self)

    def __getitem__(self, index):
        assert index == (0, -1, [65, 66, 67])
        return self

    def float(self):
        return self

    def tolist(self):
        return self.scores


@pytest.fixture
def request_data():
    tools = tuple(s.tool for s in make_skills()[:3])
    obs = Observation({"hidden": "private"}, b"data")
    return Request(Turn("Fetch a block", obs, tools, (Action("private-history"),), 4))


def test_injected_vision_scores_and_visibility(request_data, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    monkeypatch.setattr(vision, "_rgb", lambda frame: "decoded" if frame == b"data" else "wrong")
    processor = Processor()
    model = Network([0.1, 0.75, 0.5])
    planner = VisionPlanner(processor, model)
    assert planner.propose(request_data) == [Action("lower")]
    assert planner.last_scores == {"align": 0.1, "lower": 0.75, "grasp": 0.5}
    (prompt,) = processor.prompts
    assert "private" not in prompt and "Fetch a block" in prompt and "C. grasp" in prompt
    model.scores = [0.1, float("nan"), 0.9]
    with pytest.raises(ContractError, match="finite"):
        planner.propose(request_data)
    assert planner.last_scores == {}


def test_vision_input_contract(request_data):
    planner = VisionPlanner(Processor(), Network([]))
    for fields, reason in [
        ({"observation": Observation({})}, "camera"),
        ({"tools": Tabletop.tools}, "without arguments"),
        ({"tools": ()}, "2 to 26"),
    ]:
        with pytest.raises(ContractError, match=reason):
            planner.propose(Request(replace(request_data.turn, **fields)))
    planner.processor.tokenizer.encode = lambda text, add_special_tokens: [0]
    with pytest.raises(ContractError, match="distinct"):
        planner.propose(request_data)


def test_local_loading_only(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="directory"):
        VisionPlanner.from_local(tmp_path / "missing")
    seen = []
    model = Network([])
    model.config = SimpleNamespace(model_type="other")
    model.to = lambda device: model

    def load(path, **kwargs):
        assert path == tmp_path and kwargs["trust_remote_code"] is False
        assert kwargs["local_files_only"] is True
        seen.append(kwargs)
        return model if kwargs.get("use_safetensors") else Processor()

    loader = SimpleNamespace(from_pretrained=load)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoProcessor=loader, AutoModelForImageTextToText=loader),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float32="fp32"))
    assert VisionPlanner.from_local(tmp_path).model is model
    assert len(seen) == 2 and seen[-1]["dtype"] == "fp32" and seen[-1]["use_safetensors"] is True


def test_vision_requires_jpeg():
    pil = pytest.importorskip("PIL.Image")
    raw = io.BytesIO()
    pil.new("L", (4, 4)).save(raw, format="JPEG")
    assert vision._rgb(raw.getvalue()).mode == "RGB"
    with pytest.raises(ContractError, match="JPEG"):
        vision._rgb(b"not an image")
