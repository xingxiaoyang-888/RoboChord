<h1 align="center">RoboChord</h1>

<p align="center"><strong>搭建你自己的具身智能体</strong></p>

<p align="center">
  <a href="https://github.com/xingxiaoyang-888/RoboChord/actions/workflows/checks.yml"><img alt="Checks" src="https://github.com/xingxiaoyang-888/RoboChord/actions/workflows/checks.yml/badge.svg"></a>
  <a href="pyproject.toml"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-34526a"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-445044"></a>
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#架构">架构</a> ·
  <a href="#搭建你的智能体"><strong>搭建你的智能体</strong></a> ·
  <a href="#模型库">模型库</a> ·
  <a href="#仿真环境">仿真环境</a> ·
  <a href="assets/README.zh-CN.md">资产库</a> ·
  <a href="https://github.com/xingxiaoyang-888/RoboChord-Hub">工作流社区</a> ·
  <a href="https://github.com/xingxiaoyang-888/RoboChord/discussions">讨论区</a> ·
  <a href="#实验示例">实验示例</a> ·
  <a href="docs/validation.md">验证记录</a>
</p>

**从感知到行动，机器人的决策过程由你设计。**

RoboChord 是一个面向具身智能研究的开源 Python 框架。你可以自由组合**模型、Harness 和仿真环境**，也可以单独替换其中任何一部分。

用你自己的 Harness 决定何时调用模型、如何把模型输出转成机器人指令，以及何时根据反馈重新规划。每一步决策都能回放，方便你在同一任务上对比不同方案。

[在 CPU 上跑第一个智能体](#快速开始) · [用决策图连接多个模型](docs/graphs.md) · [自己写决策循环](#用-python-写一个-harness)

![四种模型接口连接到一个可选的 Harness。规划器读取目标顺序，两个策略各选一块积木。选择器可以要求重新规划，夹爪持物时则直接进入控制器。](docs/media/architecture.png)

*蓝线表示候选提案，橙色虚线表示重新规划，青绿色支路表示跳过策略调用。*

## 快速开始

准备好 Python 3.10 或更高版本和 Git，从 `main` 分支安装。入门实验可以在 CPU 上离线运行，无需 API 密钥、模型权重或物理仿真器。

```bash
python -m pip install "git+https://github.com/xingxiaoyang-888/RoboChord.git@main"
robochord init my-agent
cd my-agent
python agent.py
```

打开 `runs/first/seed-7.html`。在 **D1**，模型选出颜色，夹爪拿起珊瑚色积木。在 **D2**，Harness 读取夹爪实际拿到的颜色，直接放入同色格子，跳过一次模型调用。

**如果抓取前就决定好怎么放，会发生什么？** 在 [`agent.py`](src/robochord/starter/agent.py) 的 `pick()` 里只改一行。

```diff
-    return [Action("pick", {"block": color})]
+    return [Action("pick", {"block": color}), Action("place", {"bin": color})]
```

运行 `python agent.py --out runs/paired`，对照两份回放的时间轴。

| 回放 | 第一次决策 | Harness 何时再次读取反馈 | 决策次数 | 模型调用次数 |
| --- | --- | --- | ---: | ---: |
| `runs/first/seed-7.html` | 抓取 | 抓取后 | 6 | 3 |
| `runs/paired/seed-7.html` | 抓取并放置 | 放置后 | 3 | 3 |

两次实验都执行了六步。只有第一种写法能根据实际抓取结果调整放置动作。如果还想改变抓取顺序，把 `ChooseColor.propose` 中的 `min` 改成 `max`，再运行 `python agent.py --out runs/reverse`。

<details>
<summary>查看第一次实验的离线回放</summary>

![回放中可见夹爪拿起的积木、inspect → choose → pick 节点路径和下方六次决策](docs/media/replay.png)

点击时间轴上的任意决策，查看节点路径、模型调用顺序与动作参数。用左右方向键逐步查看，按住 `Shift` 再按方向键切换决策，按 `F` 放大画面。**Export JSON** 会一并导出已记录的相机画面，分享前请先检查内容。

</details>

## 架构

[`Agent(model, harness, env)`](src/robochord/runtime.py) 将三个 [Python 接口](src/robochord/contracts.py) 连在一起。自己的类实现对应方法即可，无需继承框架的基类。

| 组件 | 接口 | 你决定什么 |
| --- | --- | --- |
| **Model** | `propose(request) → T` | 模型返回什么。只要 Harness 知道怎样使用，返回值可以是颜色、文本、预测状态或动作序列。 |
| **Harness** | `decide(turn, model) → Sequence[Action]` | 每个模型能看到什么、这一步是否需要模型、多个提案有分歧时听谁的，以及一次执行几个动作。 |
| **Environment** | `tools`、`reset`、`step`、`close` | 机器人能观察到什么、可以做什么、环境怎样变化，以及任务何时结束。 |

运行器负责校验动作、限制仿真步数和模型调用次数，并记录轨迹。通过 Harness 收到的模型接口发出请求，运行器才能将调用计入预算。

## 搭建你的智能体

查看[六项设计自由的对照实验](docs/freedom.zh-CN.md)，或在仓库根目录运行 `python examples/freedom.py --out runs/freedom`。脚本会保存一份基线、五份单变量对照轨迹，再对同一批记录离线重评。

先选一个你想改变的设计，其余实验条件可以保持不变。

| 设计选择 | 你想研究的问题 | 从哪里动手 |
| --- | --- | --- |
| **模型** | 能否让视觉模型做规划，VLA 提出动作？ | [接入视觉规划器和策略](docs/system210.md#connect-a-vision-planner-and-openpi)，或[按名字调用多个模型](docs/graphs.md)。 |
| **架构** | 两个策略能否共用同一个目标，提案都不合适时重新规划？ | [连接决策节点](docs/graphs.md#express-your-own-control-flow-in-python)，用 `scratch` 暂存本轮候选，用 `memory` 跨步记住目标。 |
| **Harness** | 新目标出现时，要不要打断排队中的动作？ | [改变中断条件](examples/system210.py)，或[接管整个决策循环](docs/graphs.md#replace-the-whole-harness)。 |
| **机器人形态** | 同一个到达目标的策略能否同时适配 Fetch 和 Panda？ | [用 Embodiment 转换观测和指令](docs/embodiment.md)，让策略使用统一的动作定义。 |
| **仿真器** | 如果目标只在第一帧可见，智能体会怎么做？ | [用 Python 自定义环境](examples/lab.py)，编写动力学、观测和终止规则。 |
| **评价方式** | 平均每次模型调用，机器人移动了多远？ | [编写指标函数](docs/evaluation.md)，直接分析保存的轨迹，无需重跑仿真。 |

### 用 Python 写一个 Harness

下面让模型负责选积木，Harness 负责放置。代码可以独立运行，用同一个规则策略、分拣任务和随机种子，对照两种内置 Harness 和自己的实现。

```python
from robochord import Action, Agent, Chunked, Request, Stepwise
from robochord.envs import Tabletop
from robochord.models import DemoPolicy


class PlaceByColor:
    def decide(self, turn, model):
        held = turn.observation.state["held"]
        if held is not None:
            return [Action("place", {"bin": held})]
        return model.propose(Request(turn))


policy = DemoPolicy()
for harness in (Stepwise(), Chunked(3), PlaceByColor()):
    with Agent(policy, harness, Tabletop()) as agent:
        episode = agent.run(Tabletop.task, seed=7, max_steps=6)
    name = type(harness).__name__
    episode.report(f"runs/{name}.html")
    print(name, len(episode.decisions), episode.model_calls)
```

| Harness | 决策方式 | 决策次数 | 模型调用次数 |
| --- | --- | ---: | ---: |
| `Stepwise()` | 每一步都问模型 | 6 | 6 |
| `Chunked(3)` | 一次最多取三个动作 | 2 | 2 |
| `PlaceByColor()` | 每一步都看反馈，只在夹爪为空时问模型 | 6 | 3 |

如果更喜欢用配置文件连线，可以在入门项目的 [`workflow.yaml`](src/robochord/starter/workflow.yaml) 里给模型命名、连接节点，在 Python 中实现自定义逻辑并传入 [`run_workflow`](docs/workflows.md)。使用纯规则决策图时，模型列表可以写成 [`models: {}`](docs/graphs.md#a-data-only-graph)。

## 实验示例

在 [Replay Lab](https://huggingface.co/spaces/RoboChord/RoboChord-Showcase) 里逐帧查看 4 段预先录制的 MuJoCo 实验，或用 [11 条参考轨迹](https://huggingface.co/datasets/RoboChord/robochord-traces)对比 8 个官方工作流的决策过程。

### 跑一遍图中的双策略选择

[离线示例](examples/compose.py)在符号分拣环境中复现图中央的决策流程。两个本地策略看到同一份积木列表。Harness 先请策略 A 选第一块，再请策略 B 选最后一块。图两侧展示可选的模型接口和机器人形态，运行这个示例无需加载权重或安装物理引擎。

```bash
git clone https://github.com/xingxiaoyang-888/RoboChord.git
cd RoboChord
python -m pip install -e .
python examples/compose.py --out runs/compose
python examples/compose.py --reverse --out runs/reverse
```

打开 `runs/compose/seed-7.html`。初始列表是 `mint, coral, indigo`，记忆中的目标顺序是 `coral, indigo, mint`。沿时间轴查看三个分支。

| 决策 | 判断依据 | 经过的分支 | 发给环境的动作 |
| --- | --- | --- | --- |
| **D1** | 两个策略分别提议 `mint` 和 `indigo`，都没命中目标 | 排除这两项，回到规划器。只剩一个候选，跳过第二轮推理 | `pick(coral)` |
| **D2** | 观测显示夹爪已经拿到 `coral` | 从记忆节点直接进入控制器 | `place(coral)` |
| **D5** | 桌上只剩 `mint` | 规划器把唯一候选直接交给选择器 | `pick(mint)` |

对照 `runs/reverse/seed-7.html` 的 **D1**。两个策略的提案没变，目标变成了 `mint`。选择器直接接受提案 A，省去一次重新规划。

### 从你关心的问题出发

在仓库根目录运行以下示例。前三个只需要安装核心包。

| 设计 | 可以观察的行为 | 命令 |
| --- | --- | --- |
| [规划、执行和验证](examples/hierarchy.py) | 候选动作提交给仿真器之前，先检查整段抓放计划。 | `python examples/hierarchy.py --out runs/team` |
| [System 2/1/0](docs/system210.md) | 任务中途更改目标，比较立即打断和先执行完队列。 | `python examples/system210.py --out runs/priority` |
| [组合六种设计](configs/lab.yaml) | 用动力学模型比较两种动作，再把决策图换成自己的 Harness，保持模拟轨道不变。 | `python examples/lab.py --out runs/lab` |
| [一个策略，两种机器人](examples/embodiment.py) | 将同一类 XYZ 目标翻译成两种机器人指令。需要 [MuJoCo 和 PyBullet](docs/embodiment.md)。 | `python examples/embodiment.py --backend both` |

[更多工作流](docs/workflows.md#recipes) · [用相同种子比较实验](docs/experiments.md) · [给历史轨迹重新打分](docs/evaluation.md)

## 分享你的工作流

[RoboChord Hub](https://github.com/xingxiaoyang-888/RoboChord-Hub) 收录官方工作流和社区投稿。每份设计包含可运行的配置、元数据卡片和复现说明。先在本地打包并检查。

```bash
robochord share init configs/graph.yaml drafts/my-graph --title "抓取后再做决策" --author "你的公开署名" --summary "根据刚刚抓到的物体决定下一步动作。" --profile core --tag graph --derived-from feedback-sort
robochord share check drafts/my-graph
```

改动一个设计选择，在包内的 README 写清观察到的差异，再向 Hub 提交 Pull Request。这两条命令都不会自动上传文件。[投稿规范](docs/sharing.zh-CN.md) · [展示作品](https://github.com/xingxiaoyang-888/RoboChord/discussions/categories/show-and-tell) · [提问](https://github.com/xingxiaoyang-888/RoboChord/discussions/categories/q-a)

## 模型库

RoboChord 提供适配器。模型服务或权重、输入预处理、针对具体机器人的动作变换由研究者提供。

[模型与数据集合集](https://huggingface.co/RoboChord)供研究选型参考。各接口的实际验证范围见下表。

| 接口 | 可选模型与协议 | 验证范围 |
| --- | --- | --- |
| [语言和视觉服务](docs/providers.md) | OpenAI Chat Completions、OpenAI Responses、Anthropic Messages、Gemini generateContent、Ollama chat | 本地 HTTP 服务测试覆盖工具调用、JSON 文本与图片。 |
| [本地视觉模型](docs/vision.md) | 用 Transformers 图文模型选择技能 | 已用 SmolVLM 根据 MuJoCo 相机画面选择技能。 |
| [VLA 策略](docs/vla.md) | OpenVLA、OpenPI、SmolVLA、GR00T、Octo | 五种适配器均有接口测试，SmolVLA 还用真实权重和合成输入完成了推理。 |
| [自己的模型](docs/adapters.md) | 任何实现 `propose(request)` 的 Python 对象 | 选用能够处理对应返回类型的 Harness。 |

启用远程服务时，发送的观测和相机画面会传到服务端。切换机器人前，请核对相机输入、动作单位、取值范围和坐标系。

## 仿真环境

| Fetch 机械臂抓取与搬运 | Shadow Hand 灵巧手指尖跟踪 |
| :---: | :---: |
| ![Fetch 夹爪搬运方块](docs/media/pick.gif) | ![灵巧手调整指尖位置](docs/media/hand.gif) |
| [规划器与五项技能](examples/pick_skills.py) | [输出 20 维控制量的策略](src/robochord/models/hand.py) |

两段画面均来自 MuJoCo 仿真，已放慢播放。

- [MuJoCo](docs/simulation.md) 提供 Fetch 和 Shadow Hand 任务，以及 Humanoid 控制接口检查。[PyBullet](docs/backends.md#cpu-pybullet) 提供 PandaReach。
- [ManiSkill](docs/backends.md#maniskill-3) 在 CPU 上做过步进测试。[基于 Isaac Sim 的 Isaac Lab](docs/backends.md#isaac-lab-on-isaac-sim) 目前仅验证了接口。详见[验证记录](docs/validation.md)。
- [接入自己的仿真器](docs/workflows.md#replace-the-simulator-robot-interface-or-evaluation)，沿用同一套 Harness、回放与评价工具。

研究多频率控制时，可以在仓库根目录运行 [FetchReach 配置](configs/system210-reach.yaml)。

```bash
python -m pip install -e ".[sim]"
robochord workflow configs/system210-reach.yaml --out runs/reach
```

打开 `runs/reach/seed-2.html`，观察目标位置不变时，控制量如何随着夹爪移动而改变。规划器以 2 Hz 更新子目标，策略以 5 Hz 给出目标坐标，控制器以 25 Hz 读取反馈。频率按仿真时间计算。

### 搭好场景，换一套 Harness

| 工作台 · Panda 机械臂 | 厨房 · 双指龙门夹爪 |
| :---: | :---: |
| ![工作台上的 Panda 机械臂与食品](assets/workbench.png) | ![龙门夹爪搬运罐头](assets/kitchen.png) |

[仿真资产库](assets/README.zh-CN.md)提供 **16 个可移动物体、4 种布景、4 种关节组件、6 种接触材质**，并接入了依赖不同的[六种机器人](assets/robots.md)。9 份模板涵盖推移、抓放、堆叠、插销装配、分类和关节控制。

```bash
robochord assets --library --export runs/library
robochord workflow configs/scene.yaml --out runs/stepwise
robochord workflow configs/scene-chunked.yaml --out runs/chunked
python examples/panda_push.py --rgb --out runs/panda
```

前两个工作流在同一张桌子上堆叠同一块积木。打开各自的 `seed-7.html`，比较模型在哪些时刻做了决策。想换桌面材质、物体或目标位置，直接编辑导出的 `workflows/*.yaml`。[Panda 推砖示例](examples/panda_push.py)单独使用关节路点，记录指尖与砖块的实际接触。

### 保持策略不变，把梨换成纸盒

同一套策略推动梨和纸盒，第一次接触后，两个物体的运动轨迹有什么区别？[桌面资产库](assets/README.md)内置 **12 个 CC0 物体**，外观网格与碰撞体分开定义。用 `get_object("pear").add_to(...)` 就能把梨放进自己的 MuJoCo 场景，也可以导出整套 MJCF 和 URDF。

```bash
robochord assets --export runs/groceries
python examples/push_object.py --object pear --rgb --out runs/pear
python examples/push_object.py --object carton --rgb --out runs/carton
```

打开两个目录下的 `seed-7.html`，对照接触信号和运动轨迹。无显示环境可以去掉 `--rgb`。尺寸、质量和摩擦系数均为可调整的仿真预设值。

项目聚焦仿真，不包含真机驱动、部署和模型训练。

[中文入门](docs/quickstart.zh-CN.md) · [设计思路](docs/design.zh-CN.md) · [贡献指南](CONTRIBUTING.md) · [更新记录](CHANGELOG.md) · [MIT 许可证](LICENSE)
