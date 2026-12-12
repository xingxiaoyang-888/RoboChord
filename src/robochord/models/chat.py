"""Opt-in Chat Completions adapter. Tool calls are proposals, never executable code."""

from __future__ import annotations

import base64
import json
from dataclasses import asdict
from typing import Any

from ..contracts import Action, ContractError, Request


class _Endpoint:
    """OpenAI-compatible endpoint supporting text, optional JPEG and native function tools."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str,
        api_key: str | None = None,
        timeout: float = 45.0,
        client: Any = None,
    ) -> None:
        if not model.strip() or not base_url.strip():
            raise ValueError("Provide a chat model and base URL, including its API prefix")
        self.label = model
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._key = api_key
        self._timeout = timeout
        self._client = client

    def payload(self, request: Request) -> dict[str, Any]:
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
        user: str | list[Any] = content
        if image is not None:
            encoded = base64.b64encode(image).decode("ascii")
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
        if self._client is None:
            try:
                import httpx
            except ImportError as exc:
                raise ImportError("Install robochord[chat] to use ChatModel") from exc
            client = httpx
        else:
            client = self._client
        headers = {"Authorization": f"Bearer {self._key}"} if self._key else {}
        response = client.post(
            self._url, json=self.payload(request), headers=headers, timeout=self._timeout
        )
        response.raise_for_status()
        try:
            message = response.json()["choices"][0]["message"]
            if not isinstance(message, dict):
                raise ValueError("Invalid message")
            return message
        except (TypeError, ValueError, KeyError, IndexError) as exc:
            raise ContractError("Expected a chat completion with a message") from exc


class TextChatModel(_Endpoint):
    """Return plain text and leave prompting and decoding to the harness."""

    def propose(self, request: Request) -> str:
        text = self._message(request).get("content")
        if not isinstance(text, str):
            raise ContractError("Expected text in the message content")
        return text


class ChatModel(_Endpoint):
    """Return structured proposals using the provider's native function calling."""

    def payload(self, request: Request) -> dict[str, Any]:
        payload = super().payload(request)
        payload["messages"][0]["content"] = (
            "Act in the robot simulation using only the provided functions. "
            f"Return between 1 and {request.max_actions} tool calls, in execution order. "
            "You will receive a new observation after this batch. " + request.instruction
        )
        payload["tools"] = [
            {"type": "function", "function": asdict(t)} for t in request.turn.tools
        ]
        payload["tool_choice"] = "required"
        if request.max_actions == 1:
            payload["parallel_tool_calls"] = False
        return payload

    def propose(self, request: Request) -> list[Action]:
        try:
            calls = self._message(request)["tool_calls"]
            if not isinstance(calls, list) or not 1 <= len(calls) <= request.max_actions:
                raise ValueError("Wrong number of tool calls")
            actions = []
            for call in calls:
                if call["type"] != "function":
                    raise ValueError("Only function calls are accepted")
                func = call["function"]
                args = json.loads(func["arguments"])
                if not isinstance(args, dict) or not isinstance(func["name"], str):
                    raise ValueError("Invalid function arguments")
                actions.append(Action(func["name"], args))
            return actions
        except (TypeError, ValueError, KeyError, IndexError) as exc:
            raise ContractError(
                "Expected valid function tool calls within the requested budget"
            ) from exc
