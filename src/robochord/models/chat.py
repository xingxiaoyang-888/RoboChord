"""Shared transport and OpenAI Chat Completions adapters."""

from __future__ import annotations

import base64
import json
import math
from dataclasses import asdict
from typing import Any
from urllib.parse import urlsplit

from ..contracts import Action, ContractError, Request


class ChatError(ContractError):
    """A transport or provider error with a sanitized, user-facing message."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _endpoint(base_url: str, authenticated: bool, suffix: str, prefix: str) -> tuple[str, bool]:
    """Resolve the final endpoint before attaching any credentials."""
    if not isinstance(base_url, str) or any(
        not c.isprintable() or c.isspace() or c in "\\?#" for c in base_url
    ):
        raise ValueError("Use an HTTP(S) base URL without whitespace, query or fragment")
    try:
        parsed = urlsplit(base_url)
        host, port = parsed.hostname, parsed.port
    except ValueError:
        raise ValueError("Invalid chat base URL. Check the hostname and port") from None
    if (
        parsed.scheme not in ("http", "https")
        or not host
        or port == 0
        or parsed.netloc.endswith(":")
        or "@" in parsed.netloc
        or "%" in parsed.netloc
    ):
        raise ValueError("Use an absolute HTTP(S) base URL without embedded credentials")
    loopback = host in ("localhost", "127.0.0.1", "::1")
    if authenticated and parsed.scheme == "http" and not loopback:
        raise ValueError("Use HTTPS to send an API key outside localhost")
    url = base_url.rstrip("/")
    path = parsed.path.rstrip("/")
    if not path:
        url += prefix
    if not path.endswith(suffix):
        url += suffix
    return url, loopback


def _status_error(status: int) -> ChatError:
    if 300 <= status < 400:
        hint = "Redirect refused. Set base_url to the final API endpoint"
    elif status in (401, 403):
        hint = "Check the API key and model access"
    elif status == 404:
        hint = "Check the API prefix and model ID"
    elif status in (400, 422):
        hint = "Check support for function tools and image inputs, or try text mode"
    elif status == 429:
        hint = "Check the provider quota and retry later"
    elif status >= 500:
        hint = "Check the model service and retry later"
    else:
        hint = "Check the model service configuration"
    return ChatError(f"Chat endpoint returned HTTP {status}. {hint}", status_code=status)


def _context(request: Request) -> tuple[str, str | None]:
    turn = request.turn
    content = json.dumps(
        {
            "task": turn.task,
            "observation": turn.observation.state,
            "last_actions": [asdict(a) for a in turn.history[-8:]],
            "remaining_steps": turn.remaining,
        },
        ensure_ascii=False,
        allow_nan=False,
    )
    image = turn.observation.image
    return content, base64.b64encode(image).decode("ascii") if image is not None else None


def _instruction(request: Request) -> str:
    return (
        "Act in the robot simulation using only the provided functions. "
        f"Return between 1 and {request.max_actions} tool calls, in execution order. "
        "You will receive a new observation after this batch. " + request.instruction
    )


def _text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ChatError("Expected non-empty message content. Check support for text replies")
    return value


def _actions(calls: list[dict[str, Any]], limit: int) -> list[Action]:
    if not calls:
        raise ChatError("Expected function tool calls. Check tool support or try text mode")
    if len(calls) > limit:
        raise ChatError(f"Too many tool calls. Requested at most {limit}")
    try:
        actions = []
        for call in calls:
            name, args = call["name"], call["arguments"]
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(args, dict) or not isinstance(name, str) or not name.strip():
                raise ValueError("Invalid function arguments")
            json.dumps(args, allow_nan=False)
            actions.append(Action(name, args))
        return actions
    except (TypeError, ValueError, KeyError, RecursionError):
        raise ChatError("Expected named function calls with JSON object arguments") from None


class _Endpoint:
    """Shared JSON transport. Protocols override routing, headers and payloads."""

    _prefix = ""
    _protocol = "Chat Completions"

    def __init__(
        self,
        model: str,
        *,
        base_url: str,
        api_key: str | None = None,
        timeout: float = 45.0,
        client: Any = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip() or not model.isprintable():
            raise ValueError("Provide a non-empty chat model ID")
        if api_key is not None and (
            not isinstance(api_key, str) or any(not 33 <= ord(c) <= 126 for c in api_key)
        ):
            raise ValueError("Provide a raw API key without whitespace or control characters")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("Chat timeout must be a finite positive number of seconds")
        self.label = model.strip()
        self._url, self._loopback = _endpoint(
            base_url, bool(api_key), self._suffix(), self._prefix
        )
        self._key = api_key
        self._timeout = timeout
        self._client = client

    def _suffix(self) -> str:
        return "/chat/completions"

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._key}"} if self._key else {}

    def payload(self, request: Request) -> dict[str, Any]:
        raise NotImplementedError

    def _post(self, request: Request) -> dict[str, Any]:
        try:
            import httpx
        except ImportError as exc:
            raise ImportError("Install robochord[chat] to use chat adapters") from exc
        options: dict[str, Any] = {
            "json": self.payload(request),
            "headers": self._headers(),
            "timeout": self._timeout,
            "follow_redirects": False,
        }
        try:
            if self._client is None:
                # A proxy configured for Internet traffic must not receive local requests.
                response = httpx.post(self._url, trust_env=not self._loopback, **options)
            else:
                response = self._client.post(self._url, **options)
        except (httpx.TimeoutException, TimeoutError):
            raise ChatError(
                "Chat request timed out. Check the service or increase timeout"
            ) from None
        except (httpx.HTTPError, httpx.InvalidURL, OSError, ValueError):
            raise ChatError(
                "Chat request failed. Check the endpoint, network and TLS settings"
            ) from None
        if not 200 <= response.status_code < 300:
            raise _status_error(response.status_code)
        try:
            data = response.json()
            if not isinstance(data, dict) or data.get("error"):
                raise ValueError("Invalid provider response")
        except (TypeError, ValueError, RecursionError):
            raise ChatError(f"Expected a non-streaming {self._protocol} JSON response") from None
        return data


class _Completions(_Endpoint):
    def payload(self, request: Request) -> dict[str, Any]:
        content, encoded = _context(request)
        user: str | list[Any] = content
        if encoded is not None:
            user = [
                {"type": "text", "text": content},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}},
            ]
        return {
            "model": self.label,
            "messages": [
                {"role": "system", "content": request.instruction},
                {"role": "user", "content": user},
            ],
        }

    def _message(self, request: Request) -> dict[str, Any]:
        response = self._post(request)
        try:
            choice = response["choices"][0]
            message = choice["message"]
            if not isinstance(message, dict):
                raise ValueError("Invalid message")
        except (TypeError, ValueError, KeyError, IndexError, RecursionError):
            raise ChatError(
                "Expected a non-streaming Chat Completions response with choices[0].message"
            ) from None
        if choice.get("finish_reason") == "length":
            raise ChatError("Model output was truncated. Increase the service output limit")
        if choice.get("finish_reason") == "content_filter" or message.get("refusal"):
            raise ChatError("The model declined the request. Review the task and observations")
        return message


class TextChatModel(_Completions):
    """Return plain text and leave prompting and decoding to the harness."""

    def propose(self, request: Request) -> str:
        message = self._message(request)
        if message.get("tool_calls"):
            raise ChatError("The service sent tool calls in text mode")
        return _text(message.get("content"))


class ChatModel(_Completions):
    """Return structured proposals using the provider's native function calling."""

    def payload(self, request: Request) -> dict[str, Any]:
        payload = super().payload(request)
        payload["messages"][0]["content"] = _instruction(request)
        payload["tools"] = [
            {"type": "function", "function": asdict(t)} for t in request.turn.tools
        ]
        payload["tool_choice"] = "required"
        if request.max_actions == 1:
            payload["parallel_tool_calls"] = False
        return payload

    def propose(self, request: Request) -> list[Action]:
        calls = self._message(request).get("tool_calls")
        if not isinstance(calls, list):
            raise ChatError("Expected function tool calls. Check tool support or try text mode")
        if len(calls) > request.max_actions:
            raise ChatError(f"Too many tool calls. Requested at most {request.max_actions}")
        if any(not isinstance(c, dict) or c.get("type") != "function" for c in calls):
            raise ChatError("Expected function tool calls")
        return _actions([c.get("function", {}) for c in calls], request.max_actions)
