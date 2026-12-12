"""Select a non-streaming HTTP protocol independently of the decision harness."""

from __future__ import annotations

import re
from dataclasses import asdict
from typing import Any

from ..contracts import Action, Model, Request, State
from .chat import (
    ChatError,
    ChatModel,
    TextChatModel,
    _actions,
    _context,
    _Endpoint,
    _instruction,
    _text,
)

# Provider replies are mapped to named calls and visible text. Thought blocks
# never reach the harness. The runtime validates tool arguments against the task.
_Reply = tuple[list[State], list[str]]


def _blocks(value: Any) -> list[State]:
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError("Expected a list of objects")
    return value


class _Service(_Endpoint):
    def __init__(self, model: str, *, tools: bool, **kwargs: Any) -> None:
        super().__init__(model, **kwargs)
        self._tools = tools

    def _system(self, request: Request) -> str:
        return _instruction(request) if self._tools else request.instruction

    def _read(self, data: State) -> _Reply:
        raise NotImplementedError

    def propose(self, request: Request) -> list[Action] | str:
        data = self._post(request)
        try:
            calls, text = self._read(data)
            if self._tools:
                return _actions(calls, request.max_actions)
            if calls:
                raise ChatError("The service sent tool calls in text mode")
            return _text("".join(text))
        except ChatError:
            raise
        except (TypeError, ValueError, KeyError, IndexError, AttributeError, RecursionError):
            raise ChatError(f"Invalid or incomplete {self._protocol} reply") from None


class _Responses(_Service):
    _prefix = "/v1"
    _protocol = "OpenAI Responses"

    def _suffix(self) -> str:
        return "/responses"

    def payload(self, request: Request) -> State:
        context, image = _context(request)
        parts = [{"type": "input_text", "text": context}]
        if image is not None:
            parts.append({"type": "input_image", "image_url": "data:image/jpeg;base64," + image})
        body: State = {
            "model": self.label,
            "input": [{"role": "user", "content": parts}],
            "instructions": self._system(request),
            "store": False,
        }
        if self._tools:
            # Preserve each tool's schema, including its optional parameters.
            body["tools"] = [
                {"type": "function", "strict": False, **asdict(t)} for t in request.turn.tools
            ]
            body["tool_choice"] = "required"
            if request.max_actions == 1:
                body["parallel_tool_calls"] = False
        return body

    def _read(self, data: State) -> _Reply:
        if data["status"] != "completed":
            raise ChatError("Responses request did not complete. Check model output limits")
        calls, text = [], []
        for item in _blocks(data["output"]):
            if item["type"] == "reasoning":
                continue
            if item.get("status", "completed") != "completed":
                raise ValueError("Incomplete content")
            if item["type"] == "function_call":
                calls.append(item)
            elif item["type"] == "message":
                for part in _blocks(item["content"]):
                    if part["type"] != "output_text":
                        raise ChatError("Expected output text. The model may have refused")
                    text.append(part["text"])
            else:
                raise ValueError("Unexpected output item")
        return calls, text


class _Anthropic(_Service):
    _prefix = "/v1"
    _protocol = "Anthropic Messages"

    def _suffix(self) -> str:
        return "/messages"

    def _headers(self) -> dict[str, str]:
        headers = {"anthropic-version": "2023-06-01"}
        if self._key:
            headers["x-api-key"] = self._key
        return headers

    def payload(self, request: Request) -> State:
        context, image = _context(request)
        parts: list[State] = []
        if image is not None:
            source = {"type": "base64", "media_type": "image/jpeg", "data": image}
            parts.append({"type": "image", "source": source})
        parts.append({"type": "text", "text": context})
        body: State = {
            "model": self.label,
            "max_tokens": 2048,
            "messages": [{"role": "user", "content": parts}],
        }
        if system := self._system(request):
            body["system"] = system
        if self._tools:
            body["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in request.turn.tools
            ]
            # Some model families only allow auto. A text-only response in tools
            # mode is rejected locally rather than retried at the user's expense.
            body["tool_choice"] = {"type": "auto"}
            if request.max_actions == 1:
                body["tool_choice"]["disable_parallel_tool_use"] = True
        return body

    def _read(self, data: State) -> _Reply:
        if data["stop_reason"] not in ("end_turn", "tool_use"):
            raise ChatError("Anthropic did not finish. Check refusals and token limits")
        calls, text = [], []
        for part in _blocks(data["content"]):
            if part["type"] == "tool_use":
                calls.append({"name": part["name"], "arguments": part["input"]})
            elif part["type"] == "text":
                text.append(part["text"])
            elif part["type"] not in ("thinking", "redacted_thinking"):
                raise ValueError("Unexpected content block")
        if bool(calls) != (data["stop_reason"] == "tool_use"):
            raise ValueError("Inconsistent stop reason")
        return calls, text


class _Gemini(_Service):
    _prefix = "/v1beta"
    _protocol = "Gemini generateContent"

    def _suffix(self) -> str:
        # This protocol inserts the model ID directly into the path.
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", self.label):
            raise ValueError("Gemini expects a bare model ID without a path or query")
        return f"/models/{self.label}:generateContent"

    def _headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self._key} if self._key else {}

    def payload(self, request: Request) -> State:
        context, image = _context(request)
        parts: list[State] = [{"text": context}]
        if image is not None:
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": image}})
        body: State = {"contents": [{"role": "user", "parts": parts}]}
        if system := self._system(request):
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if self._tools:
            # parametersJsonSchema accepts JSON Schema. The parameters field
            # instead describes a Google Schema with different keyword support.
            declarations = [
                {
                    "name": t.name,
                    "description": t.description,
                    "parametersJsonSchema": t.parameters,
                }
                for t in request.turn.tools
            ]
            body["tools"] = [{"functionDeclarations": declarations}]
            body["toolConfig"] = {"functionCallingConfig": {"mode": "ANY"}}
        return body

    def _read(self, data: State) -> _Reply:
        candidates = _blocks(data.get("candidates", []))
        if len(candidates) != 1 or candidates[0].get("finishReason") != "STOP":
            raise ChatError(
                "Expected a completed Gemini candidate. Check limits and safety filters"
            )
        calls, text = [], []
        for part in _blocks(candidates[0]["content"]["parts"]):
            if part.get("thought"):
                continue
            if "functionCall" in part:
                call = part["functionCall"]
                calls.append({"name": call["name"], "arguments": call.get("args", {})})
            elif "text" in part:
                text.append(part["text"])
            else:
                raise ValueError("Unexpected content part")
        return calls, text


class _Ollama(_Service):
    _prefix = "/api"
    _protocol = "Ollama chat"

    def _suffix(self) -> str:
        return "/chat"

    def payload(self, request: Request) -> State:
        context, image = _context(request)
        user: State = {"role": "user", "content": context}
        if image is not None:
            user["images"] = [image]
        body: State = {
            "model": self.label,
            "messages": [{"role": "system", "content": self._system(request)}, user],
            "stream": False,
        }
        if self._tools:
            body["tools"] = [
                {"type": "function", "function": asdict(t)} for t in request.turn.tools
            ]
        return body

    def _read(self, data: State) -> _Reply:
        if data["done"] is not True or data.get("done_reason", "stop") != "stop":
            raise ChatError("Ollama response is incomplete. Check output limits")
        message = data["message"]
        calls = []
        for call in _blocks(message.get("tool_calls", [])):
            if call.get("type", "function") != "function":
                raise ValueError("Unsupported tool call")
            calls.append(call["function"])
        return calls, [message.get("content", "")]


_SERVICES = {
    "responses": _Responses,
    "anthropic": _Anthropic,
    "gemini": _Gemini,
    "ollama": _Ollama,
}

PROVIDERS = ("openai", *_SERVICES)


def make_chat(
    provider: str,
    model: str,
    *,
    base_url: str,
    api_key: str | None = None,
    timeout: float = 45.0,
    mode: str = "tools",
    client: Any = None,
) -> Model[Any]:
    """Build an adapter for a trusted API prefix. No credentials are read from the environment.

    Use tools with Stepwise or Chunked, and text with JsonHarness. See docs/providers.md
    for the request paths, image formats and authentication of each protocol.
    """
    if provider not in PROVIDERS:
        raise ValueError(f"Choose a provider from {', '.join(PROVIDERS)}")
    if mode not in ("tools", "text"):
        raise ValueError("Choose tools or text mode")
    if provider == "gemini" and isinstance(base_url, str):
        route = base_url.rstrip("/")
        if route.endswith(":generateContent") and not route.endswith(
            f"/models/{model}:generateContent"
        ):
            raise ValueError("Gemini endpoint and requested model must match")
    options: State = {
        "base_url": base_url,
        "api_key": api_key,
        "timeout": timeout,
        "client": client,
    }
    if provider == "openai":
        return (ChatModel if mode == "tools" else TextChatModel)(model, **options)
    return _SERVICES[provider](model, tools=mode == "tools", **options)
