# RoboChord

**Build robot-use agents by connecting a model, a harness and a simulator.**

[中文入门](docs/quickstart.zh-CN.md) · [项目方案](docs/design.zh-CN.md) · [Adapter guide](docs/adapters.md) · [Examples](examples) · [Validation](docs/validation.md)

RoboChord is a simulation-only Python SDK. A model proposes a result, a harness turns it into actions, and an environment defines what can actually run. Swap one component at a time to see how behavior changes. The SDK records each decision separately from the actions it executes.

```text
                    Model[Reply]
                 request ↑  ↓ text, calls, vectors, ...
                       Harness
             observation ↑  ↓ validated actions
                     Environment
```

## First run

Use Python 3.10+ in a fresh environment. Install from the checkout. No account, model weights or graphics context are needed for the symbolic demo.

```bash
git clone https://github.com/xingxiaoyang-888/RoboChord.git
cd RoboChord
python -m pip install -e .
robochord run tabletop --seed 7 --chunk 3 --report runs/sort.html
python examples/compare.py
```

Open `runs/sort.html` in a browser. Step through the gripper state, action arguments, reward and observations. The HTML includes its own data and works offline.

```python
from robochord import Agent, Chunked
from robochord.envs import Tabletop
from robochord.models import DemoPolicy

with Agent(model=DemoPolicy(), harness=Chunked(3), env=Tabletop()) as agent:
    episode = agent.run(Tabletop.task, seed=7)
    print(episode.summary())
    episode.save("runs/sort.json")
```

The built-in policy uses the state of the objects. In this task, `Stepwise()` makes six policy calls while `Chunked(3)` makes two. Both execute six actions. Try [a harness that places blocks using a rule](examples/custom_harness.py) to see how decisions can skip model inference entirely.

## Try physics

```bash
python -m pip install -e ".[sim]"
robochord run reach
robochord run pick --seed 2 --chunk 4 --rgb --report runs/pick.html
robochord run hand --seed 7 --rgb --report runs/hand.html
robochord run humanoid --steps 10 --trace runs/humanoid.json
```

| Preset | Backend | Action | Offline example |
| --- | --- | --- | --- |
| `tabletop` | Symbolic sorting | `pick`, `place` | Color matching |
| `reach` | [FetchReach-v4](https://robotics.farama.org/envs/fetch/reach/) | 4 floats | Move the end effector |
| `pick` | [FetchPickAndPlace-v4](https://robotics.farama.org/envs/fetch/pick_and_place/) | 4 floats | Approach, grip, lift and transport |
| `hand` | [HandReach-v3](https://robotics.farama.org/envs/shadow_dexterous_hand/reach/) | 20 floats | Track five fingertip targets using a Jacobian |
| `humanoid` | [Humanoid-v5](https://gymnasium.farama.org/environments/mujoco/humanoid/) | 17 floats | Zero-action interface check only |

Physics runs on CPU. Omit `--rgb` on machines without a working OpenGL context. State-only runs still support JSON and HTML. The hand example needs the default Shadow Hand kinematics. The humanoid example does not walk. These small demo policies ignore free-form instructions.

## Bring your own model and harness

```bash
python -m pip install -e ".[chat]"
robochord run tabletop --model chat --base-url http://localhost:8000/v1 --chat-model my-model
robochord run tabletop --model text --base-url http://localhost:8000/v1 --chat-model my-model
```

The commands assume you already serve a Chat Completions compatible model. Substitute your endpoint and model ID. Set `ROBOCHORD_API_KEY` in your environment if required. Native function calling uses `ChatModel` with `Stepwise` or `Chunked`. For text replies, `TextChatModel` and `JsonHarness` request and parse a single JSON action. Chat calls send the task, state, recent actions and any enabled camera image to the endpoint you specify. Use a trusted endpoint. A hosted service may charge for inference.

| Your extension | Implement | Example |
| --- | --- | --- |
| Model | `propose(request) -> Reply` | [A native policy returning action vectors](examples/policy_adapter.py) |
| Harness | `decide(turn, model) -> Sequence[Action]` | [A rule and a model in one loop](examples/custom_harness.py) |
| Simulator | `tools`, `reset(seed=...)`, `step(action)`, `close()` | [Symbolic environment](src/robochord/envs/tabletop.py) |

A model and harness must agree on their reply type. A new model can expose its native output without changing the runtime. A harness may use zero or more model calls per decision. See the [adapter guide](docs/adapters.md) for the full boundary.

## Development

```bash
python -m pip install -e ".[dev,chat,sim]"
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
python -m mypy src/robochord
python examples/validate_sim.py --seeds 10
```

The test suite uses simulated HTTP responses and never requires an API key. State-based checks use the simulator's public observations. A goal is counted on the first step that reports success. A trace records observations and actions for inspection, without restoring a physics checkpoint.

RoboChord focuses on simulation. Hardware drivers, deployment on physical robots, training pipelines and hosting models are outside the repository's scope.

## License

RoboChord is available under the [MIT License](LICENSE).
