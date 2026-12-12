# Local text and Chat Completions

For OpenAI Responses, Anthropic Messages, Gemini, Ollama and a protocol comparison, see [HTTP providers](providers.md).

Choose a path that matches your model and where it runs.

| Model | Adapter | Harness | Data crossing the boundary |
| --- | --- | --- | --- |
| A local CPU checkpoint | [RankColors](../examples/local_text.py) | `SkillHarness(Stepwise(), skills)` | The task and available color names stay in this process |
| Chat Completions with function calling | `ChatModel` | `Stepwise()` or `Chunked(n)` | The selected service receives a chat request with tool definitions |
| Chat Completions with text output | `TextChatModel` | `JsonHarness()` | The service receives the same context and a prompt asking for one JSON action |

## Run a small checkpoint on CPU

Use a separate Python environment and run from the repository root. The core package has no PyTorch dependency. If you already have a compatible CPU build, keep it.

```bash
python -m pip install -e .
python -m pip install torch "transformers>=4.45.2,<5" safetensors
python examples/local_text.py --download --seed 7 --report runs/local.html
```

The example requests the public [SmolLM2-135M-Instruct checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) at a fixed revision. The weight file is about 269 MB. The script runs on CPU with float32 weights. It uses Safetensors, disables remote model code and requests anonymous access. If you already have the checkpoint, use a local directory to run offline.

```bash
python examples/local_text.py --model-dir /path/to/snapshot --seed 7 --report runs/local.html
```

The directory needs the configuration, tokenizer including its chat template, and Safetensors weights. Set `HF_HOME` before the download if you want a specific cache directory.

**What the model decides.** The adapter scores each available color as the next completion. It chooses the lowest mean token loss, which gives multi-token labels a comparable score. The harness expands that choice into a pick and a matching place. Three proposals evaluate three, two and one candidate respectively, giving six forward passes and six environment steps. The model never generates a robot control vector in this example.

On a CPU run with the pinned snapshot, Python 3.10, PyTorch 2.0.1 and Transformers 4.45.2, seed 7 sorted coral, indigo and mint in that order. Any available color leads to a valid next skill. Task success checks the integration. In a separate first-step check, asking for coral, indigo or mint first resulted in coral each time. Measure the selected order separately if you want to evaluate instruction following.

## Connect a service

Install the HTTP extra and substitute your actual service address and model ID. The commands below expect an already running local endpoint.

```bash
python -m pip install -e ".[chat]"
robochord run tabletop --model chat --base-url http://127.0.0.1:8000/v1 --chat-model my-model
robochord run tabletop --model text --base-url http://127.0.0.1:8000/v1 --chat-model my-model
```

For direct SDK use, set a request timeout and an episode call budget separately.

```python
import os

from robochord import Agent, Stepwise
from robochord.envs import Tabletop
from robochord.models import ChatModel

model = ChatModel(
    "my-model",
    base_url="http://127.0.0.1:8000/v1",
    api_key=os.environ.get("ROBOCHORD_API_KEY"),
    timeout=30.0,
)
with Agent(model, Stepwise(), Tabletop()) as agent:
    result = agent.run(Tabletop.task, seed=7, max_steps=10, max_calls=10)
    print(result.summary())
```

- The endpoint can be an API base URL ending in `/v1` or the full `/chat/completions` URL. Supply the final URL directly. Redirects are refused. Credentials, fragments and query strings in the URL are rejected.
- The CLI uses `ROBOCHORD_API_KEY` when set. Unset it before contacting a service that needs no key. Use HTTPS for authenticated services outside `localhost`, `127.0.0.1` and `[::1]`. Use only a trusted service. Built-in loopback requests ignore environment proxy variables.
- A request contains the task, current public observation, up to eight recent actions and remaining step budget. Enabling RGB sends a JPEG alongside the state. Tool schemas appear in either the function list or the text prompt.
- `timeout` defaults to 45 seconds and applies to HTTP operations. No automatic retries are made. For connection reuse, pass a trusted `httpx.Client` as `client` and close it yourself. That client controls its own proxy and TLS configuration.

## Response contract and diagnostics

The HTTP adapter expects a non-streaming response with `choices[0].message`. A native call needs `type="function"`, a function name and JSON object arguments. The adapter accepts arguments encoded as a JSON string or as an object. Results are executed in order after validation. In text mode, the message content must contain exactly one action, for example `{"name":"pick","arguments":{"block":"mint"}}`.

| Symptom | Check |
| --- | --- |
| 401 or 403 | The key is valid for this model and service |
| 404 or redirect | The final URL includes the service's API prefix |
| 400 or 422 | The service accepts the image format and function options. Try text mode with state only |
| 429 | Provider quota and request rate |
| A timeout | Service readiness and the configured timeout |
| Missing tool calls | The model supports required function calls. Try `TextChatModel` with `JsonHarness` |
| Invalid JSON or an unknown tool | The output matches the action schema. Check [adapter contracts](adapters.md) before attempting another episode |

The adapters raise `ChatError` for HTTP and malformed completion failures. Its `status_code` is available for HTTP status errors. Error messages omit the URL, headers, task and response body. Episode files still contain the task, model label, actions and observations. Check those fields before sharing.

## Test an adapter without a model service

```bash
python -m pip install -e ".[chat,dev]"
python -m pytest -q tests/test_chat.py
```

The tests start a short-lived loopback HTTP server on a free port for both protocols. They also exercise mocked timeouts, redirects, malformed completions and unsupported action batches. They require no external service or checkpoint.
