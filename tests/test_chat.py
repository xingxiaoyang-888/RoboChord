"""Offline HTTP contract checks for multimodal tool calls and text replies."""

import json
from dataclasses import replace

import pytest

from robochord import Agent, ContractError, JsonHarness, Observation, Request, Stepwise, Turn
from robochord.envs import Tabletop
from robochord.models import ChatModel, TextChatModel

httpx = pytest.importorskip("httpx")


@pytest.mark.parametrize("native", [True, False])
def test_swap_chat_and_harness(native):
    def respond(req):
        assert req.url.path == "/v1/chat/completions"
        assert req.headers["Authorization"] == "Bearer dummy-test-value"
        body = json.loads(req.content)
        assert body["model"] == "test"
        assert ("tools" in body) == native
        content = json.loads(body["messages"][1]["content"])
        state = content["observation"]
        assert "reward" not in state and "is_success" not in state
        if state["held"]:
            name, args = "place", {"bin": state["held"]}
        else:
            name, args = "pick", {"block": state["blocks"][0]}
        if native:
            assert body["parallel_tool_calls"] is False
            msg = {
                "tool_calls": [
                    {"type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
                ]
            }
        else:
            msg = {"content": json.dumps({"name": name, "arguments": args})}
        return httpx.Response(200, json={"choices": [{"message": msg}]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        model = (ChatModel if native else TextChatModel)(
            "test",
            base_url="https://example.invalid/v1/",
            api_key="dummy-test-value",
            client=client,
        )
        ep = Agent(model, Stepwise() if native else JsonHarness(), Tabletop()).run(Tabletop.task)
    assert ep.success and ep.model_calls == 6
    assert "dummy-test-value" not in json.dumps(ep.as_dict())


def test_multimodal():
    turn = Turn("Sort", Observation({}, b"image"), Tabletop.tools, (), 3)
    model = ChatModel("demo", base_url="https://example.invalid")
    body = model.payload(Request(turn))
    assert (
        body["messages"][1]["content"][1]["image_url"]["url"] == "data:image/jpeg;base64,aW1hZ2U="
    )
    state_only = replace(turn, observation=Observation({}))
    assert isinstance(model.payload(Request(state_only))["messages"][1]["content"], str)


@pytest.mark.parametrize(
    "msg",
    [
        {},
        {"tool_calls": []},
        {"tool_calls": [{"type": "code"}]},
        {"tool_calls": [{"type": "function", "function": {"name": "pick", "arguments": "[]"}}]},
    ],
)
def test_broken_chat_response(msg):
    def respond(req):
        return httpx.Response(200, json={"choices": [{"message": msg}]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        model = ChatModel("demo", base_url="https://example.invalid", client=client)
        with pytest.raises(ContractError):
            Agent(model, Stepwise(), Tabletop()).run("Sort")
