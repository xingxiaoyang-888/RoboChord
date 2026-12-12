# Connect a language or vision service

Install `python -m pip install -e ".[chat]"` from the repository root. Select a protocol using `make_chat`. Its five values identify request and response formats. A single server may expose more than one format. The model running behind it determines whether camera input and tool calls can be combined.

## Choose a protocol

| `provider` | API and example `base_url` | Appended route | Key header |
| --- | --- | --- | --- |
| `openai` | [Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) · `https://api.openai.com/v1` | `/chat/completions` | `Authorization` with Bearer |
| `responses` | [Responses](https://developers.openai.com/api/reference/resources/responses/methods/create) · `https://api.openai.com/v1` | `/responses` | `Authorization` with Bearer |
| `anthropic` | [Messages](https://platform.claude.com/docs/en/api/messages/create) · `https://api.anthropic.com/v1` | `/messages` | `x-api-key` |
| `gemini` | [Gemini generateContent](https://ai.google.dev/api/generate-content) · `https://generativelanguage.googleapis.com/v1beta` | `/models/{model}:generateContent` | `x-goog-api-key` |
| `ollama` | [Ollama chat](https://docs.ollama.com/api/chat) · `http://127.0.0.1:11434/api` | `/chat` | Optional `Authorization` with Bearer |

Supply the API prefix including the version shown above or the full operation URL. For Gemini, pass the bare model ID and keep it identical to the ID in a full operation URL. A compatible Chat Completions server can use the `openai` adapter regardless of its model family. Choose `ollama` for the native API.

## Run one episode

The script expects a running service. Set `ROBOCHORD_MODEL` to the ID served by the endpoint. It defaults to a local Ollama server without a key. To use a hosted service, set both `ROBOCHORD_PROVIDER` and `ROBOCHORD_BASE_URL` from the same table row, then provide `ROBOCHORD_API_KEY` for that endpoint. Check the destination before sending any key or observations.

```python
import os

from robochord import Agent, Stepwise
from robochord.envs import Tabletop
from robochord.models.providers import make_chat

provider = os.environ.get("ROBOCHORD_PROVIDER", "ollama")
url = os.environ.get("ROBOCHORD_BASE_URL")
if url is None:
    if provider != "ollama":
        raise ValueError("Supply the API prefix for the selected provider")
    url = "http://127.0.0.1:11434/api"
    key = None
else:
    key = os.environ.get("ROBOCHORD_API_KEY")

model = make_chat(
    provider,
    os.environ["ROBOCHORD_MODEL"],
    base_url=url,
    api_key=key,
    mode="tools",
    timeout=30,
)
with Agent(model, Stepwise(), Tabletop()) as agent:
    episode = agent.run(Tabletop.task, seed=7, max_steps=8, max_calls=8)
    print(episode.summary())
```

- **Native tools.** Use `mode="tools"` with `Stepwise()` or `Chunked(n)`. RoboChord accepts between one and the requested number of named calls in response order. The runtime validates the whole batch before executing it. For high-level skills, wrap the harness in [SkillHarness](adapters.md#give-a-planner-skills).
- **Text JSON.** Change the mode to `"text"` and import and use `JsonHarness()` in place of `Stepwise()`. It asks for a single JSON action. Use this when the server cannot combine tools and vision. The harness rejects Markdown fences or additional commentary.
- **Vision.** Install the simulation extra and replace `Tabletop()` with `GymRobot("pick", rgb=True)` from `robochord.envs`. Pass the new environment's `task` to `agent.run`. The latest JPEG accompanies state and up to eight previous actions. To evaluate image-only behavior, [filter the state in the harness](adapters.md#control-the-information-available-to-a-model).

## Protocol differences

Each proposal is one non-streaming HTTP exchange. A later proposal includes fresh environment feedback. The adapter does not continue a server-managed conversation or run provider-hosted tools.

- OpenAI adapters request [function calls](https://developers.openai.com/api/docs/guides/function-calling) in tools mode and use JPEG data URLs for images. Responses sends `store=false` and `strict=false` to preserve optional tool parameters. Review the service's data policy separately.
- Anthropic sends `anthropic-version` set to `2023-06-01`, a 2,048-token output limit and [base64 image blocks](https://platform.claude.com/docs/en/build-with-claude/vision). It uses [automatic tool selection](https://platform.claude.com/docs/en/agents-and-tools/tool-use/parallel-tool-use) and disables parallel calls when requesting one action.
- Gemini uses `inlineData` images, `parametersJsonSchema` in [function declarations](https://ai.google.dev/api/caching) and `ANY` function selection. It reads one completed candidate, excluding thought parts.
- Ollama sends `stream=false`, [images as Base64 strings](https://docs.ollama.com/capabilities/vision) and an optional list of [function tools](https://docs.ollama.com/capabilities/tool-calling). A model may answer with prose. In tools mode an empty call list raises `ChatError`.

The Python factory reads no environment variables. It refuses redirects, URL credentials, query strings and authenticated HTTP outside loopback. The transport makes no automatic retries. If you supply your own `httpx.Client`, you control its lifetime and proxy, TLS and authentication configuration. Review task text, actions and recordings before sharing. See [error handling](chat.md#response-contract-and-diagnostics) and [episode budgets](experiments.md#budgets-errors-and-replay).

## Verification

```bash
python -m pip install -e ".[chat,dev]"
python -m pytest -q tests/test_chat.py tests/test_providers.py
```

The [protocol tests](../tests/test_providers.py) run a local HTTP server for each of the five protocols in both modes. The server checks wire formats using fixed replies and an image byte fixture. Each response drives a symbolic action. Other tests verify request limits, incomplete generations, malformed calls, error redaction and redirects. These checks establish interoperability with the fixtures. They make no hosted calls and do not test a deployed model's visual reasoning or task success.
