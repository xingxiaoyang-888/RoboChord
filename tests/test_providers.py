"""All five HTTP protocols use local fixtures. No account or model service is required."""

import base64
import json
import traceback
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import pytest

from robochord import Action, Agent, JsonHarness, Observation, Request, Stepwise, Turn
from robochord.envs import Tabletop
from robochord.models import ChatError
from robochord.models.providers import PROVIDERS, make_chat

httpx = pytest.importorskip("httpx")
ROOTS = {
    "openai": ("/v1", "/chat/completions"),
    "responses": ("/v1", "/responses"),
    "anthropic": ("/v1", "/messages"),
    "gemini": ("/v1beta", "/models/fixture-1.0:generateContent"),
    "ollama": ("/api", "/chat"),
}
PICK = {"name": "pick", "arguments": {"block": "mint"}}
PLACE = {"name": "place", "arguments": {"bin": "mint"}}
FRAME = b"\xff\xd8fixture\xff\xd9"


def _reply(provider, calls):
    """A non-streaming response with calls, or a JSON action in a text reply."""
    text = json.dumps(PICK)
    if provider in ("openai", "ollama"):
        message = {"role": "assistant", "content": "" if calls else text}
        if calls:
            funcs = calls
            if provider == "openai":
                funcs = [{**f, "arguments": json.dumps(f["arguments"])} for f in calls]
            message["tool_calls"] = [{"type": "function", "function": f} for f in funcs]
        if provider == "openai":
            return {"choices": [{"message": message}]}
        return {"message": message, "done": True, "done_reason": "stop"}
    if provider == "responses":
        items = [
            {"type": "function_call", "name": f["name"], "arguments": json.dumps(f["arguments"])}
            for f in calls
        ]
        if not items:
            items.append({"type": "message", "content": [{"type": "output_text", "text": text}]})
        return {"status": "completed", "output": [{"type": "reasoning"}, *items]}
    if provider == "anthropic":
        items = [{"type": "tool_use", "name": f["name"], "input": f["arguments"]} for f in calls]
        return {
            "stop_reason": "tool_use" if items else "end_turn",
            "content": [{"type": "thinking", "thinking": "private"}]
            + (items or [{"type": "text", "text": text}]),
        }
    assert provider == "gemini"
    items = [{"functionCall": {"name": f["name"], "args": f["arguments"]}} for f in calls]
    parts = [{"thought": True, "text": "private"}] + (items or [{"text": text}])
    return {"candidates": [{"content": {"parts": parts}, "finishReason": "STOP"}]}


def _check_request(provider, mode, headers, body):
    encoded = base64.b64encode(FRAME).decode("ascii")
    data_uri = "data:image/jpeg;base64," + encoded
    schema = Tabletop.tools[0].parameters
    if provider != "gemini":
        assert body["model"] == "fixture-1.0"
    if provider not in ("anthropic", "gemini"):
        assert headers["authorization"] == "Bearer test-only"
    else:
        assert "authorization" not in headers
    tools = body.get("tools")
    assert bool(tools) == (mode == "tools")
    if provider in ("openai", "ollama"):
        system, user = body["messages"]
        instruction = system["content"]
        if provider == "ollama":
            assert body["stream"] is False
            assert user["images"] == [encoded]
            context = user["content"]
        else:
            context = user["content"][0]["text"]
            assert user["content"][1]["image_url"]["url"] == data_uri
        if tools:
            assert tools[0]["function"]["parameters"] == schema
    elif provider == "responses":
        instruction = body["instructions"]
        assert body["store"] is False
        text, image = body["input"][0]["content"]
        assert text["type"] == "input_text"
        context = text["text"]
        assert image == {"type": "input_image", "image_url": data_uri}
        if tools:
            assert body["tool_choice"] == "required" and not body["parallel_tool_calls"]
            assert tools[0]["parameters"] == schema and tools[0]["strict"] is False
    elif provider == "anthropic":
        assert headers["x-api-key"] == "test-only"
        assert headers["anthropic-version"] == "2023-06-01"
        assert body["max_tokens"] > 0
        instruction = body["system"]
        image, text = body["messages"][0]["content"]
        context = text["text"]
        assert image["source"] == {"type": "base64", "media_type": "image/jpeg", "data": encoded}
        if tools:
            assert tools[0]["input_schema"] == schema
            assert body["tool_choice"]["disable_parallel_tool_use"]
    else:
        assert headers["x-goog-api-key"] == "test-only"
        instruction = body["systemInstruction"]["parts"][0]["text"]
        text, image = body["contents"][0]["parts"]
        context = text["text"]
        assert image["inlineData"] == {"mimeType": "image/jpeg", "data": encoded}
        if tools:
            assert tools[0]["functionDeclarations"][0]["parametersJsonSchema"] == schema
            assert body["toolConfig"]["functionCallingConfig"]["mode"] == "ANY"
    assert ("tool calls" if tools else "JSON object") in instruction
    if mode == "text":
        assert "pick" in instruction and "place" in instruction
    decoded = json.loads(context)
    assert decoded["task"] == "分拣"
    assert decoded["remaining_steps"] == 1 and decoded["last_actions"] == []
    assert "mint" in decoded["observation"]["blocks"]
    assert "test-only" not in json.dumps(body)


@pytest.mark.parametrize("provider", ROOTS)
@pytest.mark.parametrize("mode", ["tools", "text"])
def test_live_loopback_with_camera(provider, mode, monkeypatch):
    class CameraTable(Tabletop):
        def reset(self, *, seed):
            return replace(super().reset(seed=seed), image=FRAME)

    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers, body))
            response = json.dumps(_reply(provider, [PICK] if mode == "tools" else [])).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    prefix, suffix = ROOTS[provider]
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        worker.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}" + prefix
            if mode == "text":
                url += suffix
            model = make_chat(
                provider,
                "fixture-1.0",
                base_url=url + "/",
                mode=mode,
                api_key="test-only",
                timeout=3,
            )
            harness = Stepwise() if mode == "tools" else JsonHarness()
            with Agent(model, harness, CameraTable()) as agent:
                run = agent.run("分拣", max_steps=1, max_calls=1)
        finally:
            server.shutdown()
            worker.join(timeout=2)
    assert run.steps[0].action == Action(**PICK) and run.model_calls == 1
    assert run.steps[0].observation.state["held"] == "mint"
    assert "test-only" not in json.dumps(run.as_dict())
    ((path, headers, body),) = requests
    assert path == prefix + suffix
    _check_request(provider, mode, headers, body)


def _propose(provider, data, *, mode="tools", limit=1, status=200):
    sent = []

    def respond(request):
        sent.append(request)
        return httpx.Response(status, json=data, headers={"Location": "https://other.invalid"})

    with httpx.Client(transport=httpx.MockTransport(respond), follow_redirects=True) as client:
        model = make_chat(
            provider,
            "model",
            mode=mode,
            base_url="https://test.invalid/secret",
            api_key="secret",
            client=client,
        )
        turn = Turn("secret-task", Observation({}), Tabletop.tools, (), 3)
        try:
            return model.propose(Request(turn, max_actions=limit))
        finally:
            assert len(sent) == 1


@pytest.mark.parametrize("provider", PROVIDERS)
def test_ordered_calls_and_budget(provider):
    reply = _reply(provider, [PICK, PLACE])
    assert _propose(provider, reply, limit=2) == [Action(**PICK), Action(**PLACE)]
    with pytest.raises(ChatError, match="at most"):
        _propose(provider, reply)
    with pytest.raises(ChatError):
        _propose(provider, _reply(provider, []))
    with pytest.raises(ChatError):
        _propose(provider, _reply(provider, [PICK]), mode="text")
    with pytest.raises(ChatError):
        _propose(provider, _reply(provider, [{"name": "pick", "arguments": []}]))


@pytest.mark.parametrize("provider", PROVIDERS)
def test_protocol_errors_are_sanitized(provider):
    payload = {"untrusted": "secret-response"}
    for status in (200, 307, 401):
        with pytest.raises(ChatError) as error:
            _propose(provider, payload, status=status)
        assert "secret" not in "".join(traceback.format_exception(error.value))
    with pytest.raises(ValueError, match="HTTPS"):
        make_chat(provider, "model", base_url="http://example.invalid", api_key="secret")


@pytest.mark.parametrize(
    ("provider", "fields"),
    [
        ("responses", {"status": "incomplete"}),
        ("anthropic", {"stop_reason": "max_tokens"}),
        (
            "gemini",
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"functionCall": {"name": "pick", "args": {"block": "mint"}}}
                            ]
                        },
                        "finishReason": "MAX_TOKENS",
                    }
                ]
            },
        ),
        ("ollama", {"done": False}),
        ("ollama", {"done_reason": "length"}),
    ],
)
def test_reject_partial_calls(provider, fields):
    with pytest.raises(ChatError):
        _propose(provider, {**_reply(provider, [PICK]), **fields})


def test_provider_options():
    with pytest.raises(ValueError, match="match"):
        make_chat(
            "gemini", "x", base_url="https://example.invalid/v1beta/models/y:generateContent"
        )
    assert set(PROVIDERS) == set(ROOTS)
    with pytest.raises(ValueError, match="provider"):
        make_chat("unknown", "x", base_url="https://example.invalid")
    with pytest.raises(ValueError, match="mode"):
        make_chat("openai", "x", mode="unsupported", base_url="https://example.invalid")
    for model in ("../secrets", "model?key=abc", "x/path", "x%2Fpath"):
        with pytest.raises(ValueError, match="bare model"):
            make_chat("gemini", model, base_url="https://example.invalid")
