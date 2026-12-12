# Connect a vision-language-action policy

A VLA checkpoint is tied to its input sensors, state representation, action units and training statistics. RoboChord binds a loaded policy to a simulation. You choose the checkpoint, observation transform and control mapping. The core SDK does not import any of the upstream ML frameworks.

## Start without a checkpoint

```bash
python -m pip install -e ".[sim]"
python examples/vla.py --seed 7 --report runs/reach-adapter.html
```

[This example](../examples/vla.py) exercises the OpenPI calling convention with a deterministic fixture in FetchReach. It reads the endpoint and the goal, returns two Cartesian displacements in meters and converts each into four native controls. Seed 7 reached the goal in three actions and two calls. This checks the adapter and the simulator together. It does not measure a trained policy.

## Run a real SmolVLA checkpoint on CPU

Use a separate Python environment with RoboChord, LeRobot 0.4.4, the LeRobot SmolVLA extra (including num2words), Transformers 4.57.6, PyTorch 2.6.0 and torchvision 0.21.0. The example uses local files and runs independently of MuJoCo. Prepare two directories using these exact revisions.

1. Download the JSON and Safetensors files for [SmolVLA base](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6), including both processor pipelines and their statistics. The main weight file is 906,712,520 bytes and its SHA-256 is `7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb`.
2. Download the JSON and TXT files for the [SmolVLM2 tokenizer and processor](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/tree/4cde9d208e19519c36917aa170fffc7e381aa0ad). The backbone parameters already live in the SmolVLA checkpoint.

```bash
python examples/vla.py --smolvla /path/to/smolvla_base --processor /path/to/smolvlm2 --seed 7
```

The CPU check loaded the full policy with strict key matching. It sent three black 256 × 256 frames, a zero six-element state and the instruction “Pick up the cube.” through the two LeRobot processor pipelines and the RoboChord adapter. The result was 50 finite six-dimensional actions. This tests model execution and output conversion. No simulator consumed these actions. To evaluate manipulation, supply real simulator observations and an explicit mapping for the target action space.

## Bind a policy

Use `from robochord.models.vla import make_vla, rgb_frame`. Install the selected upstream SDK in its own environment. Load a compatible checkpoint in evaluation mode, then bind it using the arguments below. Every adapter returns a model for `Stepwise()` or `Chunked(n)`.

| Family | Required keyword arguments after the loaded policy | Upstream contract |
| --- | --- | --- |
| `openvla` | `processor` and `unnorm_key` | [OpenVLA](https://huggingface.co/openvla/openvla-7b) encodes a prompt and PIL RGB image. `predict_action` returns one vector. |
| `openpi` | `encode` | [OpenPI](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/policies/policy.py) accepts a dictionary through `infer` and returns `actions` with shape `[T, D]`. π₀ and π₀.₅ share this interface. |
| `smolvla` | `encode`, `preprocessor` and `postprocessor` | [LeRobot SmolVLA](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/smolvla/modeling_smolvla.py) returns `[1, T, D]` from `predict_action_chunk`. The postprocessor receives `[T, D]`. |
| `gr00t` | `encode` and `action_keys` | [NVIDIA Gr00tPolicy](https://github.com/NVIDIA/Isaac-GR00T/blob/main/gr00t/policy/gr00t_policy.py) returns `(groups, info)` from `get_action`. Each named group has shape `[1, T, D]`. |
| `octo` | `encode`, `next_rng` and `statistics` | [OctoModel](https://github.com/octo-models/octo/blob/main/octo/model/octo_model.py) uses `create_tasks` and `sample_actions`. The returned batch has shape `[1, T, D]`. |

`T` is the policy horizon. `D` counts controls per step. Adapters for batched methods accept exactly one simulator instance. A narrow horizon requests a prefix of a fresh prediction. Remaining rows are discarded. A single policy proposal can run many internal denoising iterations.

The example below takes an already loaded OpenPI policy or compatible client. The encoder must match that specific checkpoint.

```python
from robochord import Agent, Chunked
from robochord.models.vla import make_vla


def evaluate(policy, encoder, convert, simulator, task, checkpoint):
    model = make_vla("openpi", policy, encode=encoder, map_action=convert, label=checkpoint)
    with Agent(model, Chunked(4), simulator) as agent:
        return agent.run(task, seed=7, max_steps=50, max_calls=20)
```

- `encode(request)` builds a dictionary from `request.turn.observation` and `request.turn.task`. `rgb_frame(request)` decodes the current JPEG to a PIL RGB image and requires Pillow. Enable RGB on the environment. Supply additional views and history through your own environment or encoder if needed.
- `map_action(vector, request)` converts one unnormalized model vector into one simulator vector. It runs after any upstream postprocessing. Omit it only when frame, scale, actuator order, control period and gripper conventions agree. The runner validates the resulting `control(values)` actions against the environment before executing the first step of a chunk.
- `label` appears in the episode and can identify the checkpoint revision. Keep credentials and private paths out of it. Create a fresh adapter per episode. The caller owns the lifetime of loaded policies, model clients and any stateful encoders.

## Checkpoint-specific notes

**OpenVLA.** Supply a processor for the same checkpoint and its dataset normalization key. The adapter uses the standard instruction prompt and greedy prediction. It infers `device` and `dtype` from the policy unless overridden. A seven-dimensional prediction that includes rotation needs explicit mapping before use with a four-dimensional Fetch controller.

**OpenPI.** Use a local policy or a [policy client](https://github.com/Physical-Intelligence/openpi/blob/main/docs/remote_inference.md). A remote client sends the encoded data to its configured server. If no `prompt` is provided, the adapter uses the task. The [LIBERO input transform](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/policies/libero_policy.py) expects state, an external camera and a wrist camera. A single Fetch frame cannot supply both views.

**SmolVLA.** Provide the checkpoint's [processor pipelines](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/smolvla/processor_smolvla.py) to handle batching, tokenization and normalization. The default `task` is the turn instruction. The wrapper resets policy state on empty history and calls the chunk API directly to refresh the plan.

**GR00T.** Use the grouped `Gr00tPolicy` interface. Encode `video` with shape `[1, T, H, W, 3]`, `state` with shape `[1, T, D]` and `language` as nested strings, each under the checkpoint's modality keys. Pass every output group in simulator order, for example `action_keys=("arm", "gripper")`. The adapter checks horizons and concatenates each time step in that order.

**Octo.** Include `timestep_pad_mask` and the required images with batch and time axes. Return a fresh JAX key from `next_rng()` on every proposal. Supply the action statistics for the chosen dataset with `mean` and `std`. The adapter creates the language task from the current turn.

## Verification

[Interface tests](../tests/test_vla.py) check all five method signatures, batch and action shapes, explicit group order, malformed output and simulator validation using fixtures. Run `python -m pytest -q tests/test_vla.py` with the development and simulation extras. Passing these tests does not establish checkpoint quality or compatibility with arbitrary robot tasks.
