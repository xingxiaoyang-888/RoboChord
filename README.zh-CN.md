<h1 align="center">RoboChord</h1>

<p align="center"><strong>搭建你自己的具身智能体</strong></p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="docs/quickstart.zh-CN.md">中文入门</a> ·
  <a href="docs/design.zh-CN.md">设计思路</a> ·
  <a href="examples">实验示例</a> ·
  <a href="docs/validation.md">验证记录</a>
</p>

**基础模型在机器人策略里应该负责哪一步？** 它可以规划子任务，预测几个候选动作的后果，也可以直接输出动作。夹爪已经拿到积木时，还要再问一次模型吗？

RoboChord 是一个面向机器人仿真的 Python 框架。你可以在自己的项目里搭建智能体，固定任务和模型，只改变决策方式，再从回放中找出两次行为开始分岔的那一步。

![积木分拣实验回放，展示环境状态、决策图与逐步时间轴](docs/media/replay.png)

## 从一个可以改动的实验开始

准备好 Python 3.10 或更高版本和 Git。安装后，入门实验可以在 CPU 上离线运行，无需 API 密钥、模型权重或物理仿真器。

```bash
python -m pip install "git+https://github.com/xingxiaoyang-888/RoboChord.git@main"
robochord init my-agent
cd my-agent
python agent.py
```

打开 `runs/first/seed-7.html`，在时间轴上选择前两次决策。

| 决策 | 经过的节点 | 夹爪做了什么 |
| --- | --- | --- |
| D1 | `inspect → choose → pick` | 夹爪为空，模型选出颜色，程序把颜色转成抓取动作 |
| D2 | `inspect → release` | 夹爪已有积木，程序读取颜色，直接放进同色格子 |

把 `agent.py` 中 `ChooseColor.propose` 的 `min` 改成 `max`，运行 `python agent.py --out runs/reverse`。对照两份回放，第一块积木从珊瑚色变成了薄荷色。两次实验都用了 6 步、调用了 3 次模型。只看汇总数字，会错过这次策略变化。

要改变决策流程，编辑 [`workflow.yaml`](src/robochord/starter/workflow.yaml) 里的节点和连线。要换模型、写自己的节点或加入评价指标，在 [`agent.py`](src/robochord/starter/agent.py) 里实现并注册它们。

## 六个可以独立改变的设计选择

一次实验通过三个核心接口串起来。**Model** 接收请求，给出建议。**Harness** 决定何时请求模型、如何把建议转成动作。**Environment** 执行动作，返回新的观测。研究者可以沿着这条闭环改变六个方面的设计。

| 你想研究什么 | 可以怎么改 |
| --- | --- |
| 模型 | 用 [ModelRouter](docs/graphs.md) 给多个模型命名，同一轮决策里既能取文本，也能取动作序列 |
| 架构 | 在 [决策图](configs/graph.yaml) 中连接节点，按观测分支、循环重试，用记忆保存跨步骤信息 |
| Harness | 实现 [`decide(turn, model)`](docs/adapters.md)，自己决定何时推理、何时执行、多久读取一次反馈 |
| 机器人形态 | 用 [Embodiment](docs/embodiment.md) 转换传感器读数和动作，让同一策略控制 Fetch 与 Panda |
| 仿真器 | 注册[自己的环境](examples/lab.py)，定义动力学、任务、奖励和终止条件 |
| 评价方式 | 写一个接收 `Episode` 的[指标函数](docs/evaluation.md)，直接给历史轨迹重新打分 |

## 固定模型，只换 Harness

下面的代码可以独立运行。三种方案使用同一个分拣任务、同一个初始种子和同一套规则策略。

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
for loop in (Stepwise(), Chunked(3), PlaceByColor()):
    with Agent(policy, loop, Tabletop()) as agent:
        episode = agent.run(Tabletop.task, seed=7, max_steps=6)
    print(type(loop).__name__, len(episode.steps), episode.model_calls)
```

| Harness | 仿真步数 | 模型调用次数 | 何时请求模型 |
| --- | ---: | ---: | --- |
| `Stepwise()` | 6 | 6 | 每一步 |
| `Chunked(3)` | 6 | 2 | 每次执行完一段动作，最多三步 |
| `PlaceByColor()` | 6 | 3 | 只有夹爪为空时 |

## 在一个实验里组合六种设计

如果目标只在第一帧可见，记住目标并比较两种动作，值得多花几次推理吗？[轨道小车实验](examples/lab.py)提供了两套可修改的方案。一套让两个策略分别提出动作，再用动力学公式预测小车的位置。另一套每次只走一小步。两者共用同一条轨道和反向安装的电机。

```bash
git clone https://github.com/xingxiaoyang-888/RoboChord.git
cd RoboChord
python -m pip install -e .
python examples/lab.py --out runs/lab
robochord score runs/lab/lookahead/seed-7.json runs/lab/single/seed-7.json
```

种子为 7 时，两辆小车都移动了 7 个单位。预测方案用了 **4 步、12 次模型调用**，固定短步方案用了 **7 步、7 次调用**。打开两份 JSON 旁的 HTML 回放，就能看到决策图何时记住目标，以及向前移动的动作怎样变成负的电机指令。试试修改[工作流](configs/lab.yaml)，或用自己的[指标](docs/evaluation.md)给已有轨迹重新打分。

## 把决策放进机器人仿真

| Fetch 机械臂抓取与搬运 | Shadow Hand 灵巧手指尖跟踪 |
| :---: | :---: |
| ![Fetch 夹爪搬运方块](docs/media/pick.gif) | ![灵巧手调整指尖位置](docs/media/hand.gif) |
| [技能规划](examples/pick_skills.py) | [手部控制策略](src/robochord/models/hand.py) |

两段画面均来自 MuJoCo 仿真，已放慢播放。研究多频率控制时，可以选用 [System 2/1/0](docs/system210.md)。在 [FetchReach 配置](configs/system210-reach.yaml)中，规划器以 2 Hz 更新子目标，策略以 5 Hz 给出目标坐标，控制器以 25 Hz 读取反馈。频率按仿真时间计算。

## 接口与验证范围

- [语言与视觉模型](docs/providers.md)支持 OpenAI Chat Completions、Responses、Anthropic Messages、Gemini 和 Ollama 五种协议，已用本地服务测试。另有 [SmolVLM](docs/vision.md) 读取仿真画面选择技能的示例。
- [动作模型](docs/vla.md)提供 OpenVLA、OpenPI、SmolVLA、GR00T 和 Octo 适配器。SmolVLA 使用真实权重和合成输入做过推理，其余四类通过接口测试。接入时需提供匹配的权重、输入变换与动作映射。
- [仿真后端](docs/backends.md)已实跑 MuJoCo 和 PyBullet。ManiSkill 在 CPU 上做过基础步进测试。Isaac Lab 目前仅验证了接口。

## 检查与分享回放

在 **Overview** 看决策路径，点击曲线跳到对应步骤。在 **Decision** 查看模型调用顺序、动作参数与机器人实际收到的指令。**Observation** 展示当步观测，**Run** 列出实验配置和指标。

按空格播放或暂停，用左右方向键逐步查看，按住 `Shift` 再按方向键切换决策，按 `F` 放大画面。回放是可离线打开的单个 HTML 文件。**Export JSON** 会一并导出已记录的相机画面，分享前请先检查内容。用 `robochord replay trace.json --report review.html` 可以从轨迹重新生成回放。

项目聚焦仿真，不包含真机部署与模型训练。启用远程服务后，观测和已开启的相机画面会发送到所选服务。

[贡献指南](CONTRIBUTING.md) · [更新记录](CHANGELOG.md) · [MIT 许可证](LICENSE)
