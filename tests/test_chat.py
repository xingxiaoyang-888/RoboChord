"""Transport contracts and loopback tests. No provider credentials or hosted services."""

import json
import traceback
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import pytest

from robochord import Agent, ContractError, JsonHarness, Observation, Request, Stepwise, Turn
from robochord.envs import Tabletop
from robochord.models import ChatError, ChatModel, TextChatModel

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


def test_two_ordered_tool_calls_with_mixed_argument_encodings():
    def respond(req):
        assert "parallel_tool_calls" not in json.loads(req.content)
        functions = [
            {"name": "pick", "arguments": '{"block":"mint"}'},
            {"name": "place", "arguments": {"bin": "mint"}},
        ]
        calls = [{"type": "function", "function": f} for f in functions]
        return httpx.Response(200, json={"choices": [{"message": {"tool_calls": calls}}]})

    turn = Turn("Sort", Tabletop().reset(seed=7), Tabletop.tools, (), 2)
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        model = ChatModel("test", base_url="https://example.invalid", client=client)
        result = model.propose(Request(turn, max_actions=2))
    assert [a.name for a in result] == ["pick", "place"]
    assert result[0].arguments["block"] == result[1].arguments["bin"] == "mint"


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


@pytest.mark.parametrize("native", [True, False])
def test_loopback_episode(native, monkeypatch):
    """Exercise a real HTTP request, header encoding and body decoding for each step."""
    received = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((self.path, self.headers.get("Authorization"), body))
            state = json.loads(body["messages"][1]["content"])["observation"]
            if state["held"]:
                action = {"name": "place", "arguments": {"bin": state["held"]}}
            else:
                action = {"name": "pick", "arguments": {"block": state["blocks"][0]}}
            if "tools" in body:
                function = {**action, "arguments": json.dumps(action["arguments"])}
                message = {"tool_calls": [{"type": "function", "function": function}]}
            else:
                message = {"content": json.dumps(action)}
            data = json.dumps({"choices": [{"message": message}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            endpoint = f"http://127.0.0.1:{server.server_port}/v1/"
            if native:
                model = ChatModel("test", base_url=endpoint, api_key="loopback-only")
                harness = Stepwise()
            else:
                model = TextChatModel("test", base_url=endpoint + "chat/completions")
                harness = JsonHarness()
            with Agent(model, harness, Tabletop()) as agent:
                run = agent.run("按颜色分拣积木", seed=7)
        finally:
            server.shutdown()
            thread.join(timeout=2)
    assert run.success and run.model_calls == len(received) == 6
    for i, (path, auth, body) in enumerate(received):
        assert path == "/v1/chat/completions"
        assert auth == ("Bearer loopback-only" if native else None)
        assert ("tools" in body) is native
        msg = json.loads(body["messages"][1]["content"])
        assert msg["task"] == "按颜色分拣积木" and len(msg["last_actions"]) == i


@pytest.mark.parametrize(
    "url",
    [
        "example.invalid",
        "file:///private",
        "https://host:65536/v1",
        "http://remote.invalid/v1",
        "http://localhost.example/v1",
        "http://localhost@remote.invalid/v1",
        "https://u:secret@host/v1",
        "https://host/v1?api_key=secret",
        "https://host/v1#secret",
        "https://host/v1\nsecret",
        "http://127.0.0.1\\@remote.invalid",
    ],
)
def test_reject_unsafe_urls_before_auth(url):
    with pytest.raises(ValueError) as err:
        ChatModel("test", base_url=url, api_key="secret")
    assert "secret" not in str(err.value)


@pytest.mark.parametrize("timeout", [0, -1, True, float("nan"), float("inf")])
def test_invalid_timeout(timeout):
    with pytest.raises(ValueError, match="timeout"):
        ChatModel("test", base_url="https://example.invalid", timeout=timeout)


def test_no_credential_in_headers_or_traceback_on_invalid_key():
    with pytest.raises(ValueError, match="API key") as error:
        ChatModel("test", base_url="https://example.invalid", api_key="secret\nwrong")
    assert "secret" not in str(error.value)


@pytest.mark.parametrize(
    ("status", "hint"),
    [
        (307, "Redirect"),
        (401, "API key"),
        (404, "prefix"),
        (422, "tools"),
        (429, "quota"),
        (503, "service"),
    ],
)
def test_provider_errors_are_sanitized_and_not_retried(status, hint):
    calls = []

    def respond(req):
        calls.append(req)
        return httpx.Response(
            status, text="secret-error", headers={"Location": "https://other.invalid"}
        )

    with httpx.Client(transport=httpx.MockTransport(respond), follow_redirects=True) as client:
        model = ChatModel(
            "test",
            base_url="https://example.invalid/secret-prefix",
            api_key="secret-key",
            client=client,
        )
        task = "secret-task"
        with pytest.raises(ChatError, match=hint) as error:
            Agent(model, Stepwise(), Tabletop()).run(task)
    assert error.value.status_code == status
    assert "secret" not in "".join(traceback.format_exception(error.value))
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("error_class", "hint"), [(httpx.ConnectError, "network"), (httpx.ReadTimeout, "timed out")]
)
def test_transport_errors_are_sanitized(error_class, hint):
    def respond(req):
        raise error_class("secret-provider-message", request=req)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        model = ChatModel("test", base_url="https://example.invalid", client=client)
        with pytest.raises(ChatError, match=hint) as error:
            Agent(model, Stepwise(), Tabletop()).run("Sort")
    assert error.value.status_code is None
    assert "secret" not in "".join(traceback.format_exception(error.value))


@pytest.mark.parametrize(
    ("body", "hint"),
    [
        ("secret-broken-json", "Chat Completions"),
        ({"choices": []}, "Chat Completions"),
        ({"choices": [{"finish_reason": "length", "message": {"tool_calls": []}}]}, "truncated"),
        ({"choices": [{"message": {"refusal": "secret-reason"}}]}, "declined"),
        ({"choices": [{"message": {"tool_calls": [{}, {}]}}]}, "at most 1"),
    ],
)
def test_invalid_completion_is_actionable(body, hint):
    def respond(req):
        return (
            httpx.Response(200, content=body)
            if isinstance(body, str)
            else httpx.Response(200, json=body)
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        model = ChatModel("test", base_url="https://example.invalid", client=client)
        with pytest.raises(ChatError, match=hint) as error:
            Agent(model, Stepwise(), Tabletop()).run("Sort")
    assert "secret" not in "".join(traceback.format_exception(error.value))
