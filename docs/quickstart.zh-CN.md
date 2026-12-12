# 从第一条动作开始

[English](../README.md) · [六项设计自由](freedom.zh-CN.md) · [分享工作流](sharing.zh-CN.md) · [项目设计与路线图](design.zh-CN.md) · [接口参考](adapters.md) · [验证记录](validation.md)

RoboChord 使用 [MIT 许可证](../LICENSE)。

RoboChord 让你在同一仿真任务里替换模型和 Harness。Harness 是你写的决策程序。它决定模型能看到什么、什么时候被调用、如何解读返回值、执行几步再看环境。

## 先创建自己的项目

使用 Python 3.10 或更新版本。在独立环境中安装开发版后，执行以下命令。

```bash
python -m pip install "git+https://github.com/xingxiaoyang-888/RoboChord.git@main"
robochord init my-agent
cd my-agent
python agent.py
```

打开 `runs/first/seed-7.html`，依次点 D1 和 D2。第一次决策调用模型，选出一种颜色。第二次直接按夹爪里积木的颜色放置。把 `agent.py` 里的 `min` 改成 `max`，再运行 `python agent.py --out runs/reverse`，就能看到两次运行首先拿起了不同的积木。整个实验在 CPU 上离线运行。

| 想改什么 | 从哪里开始 |
| --- | --- |
| 模型 | 在 `agent.py` 中替换 `ChooseColor`，或注册多个模型 |
| 系统架构 | 在 `workflow.yaml` 中改变节点、分支和连接顺序 |
| Harness | 通过 `type: local` 接入自己的 `decide(turn, model)`，自行决定何时调用模型 |
| 机器人形态 | 实现 `Embodiment`，转换传感器读数、策略目标和原生指令 |
| 仿真器 | 用 `backend: local` 绑定自己的仿真环境工厂 |
| 评价方式 | 修改 `holding_steps` 或用 `evaluate` 对旧轨迹计算新指标 |

`init` 只会创建新目录。若文件夹已存在，请换一个项目名。接下来各节的 `examples/` 和 `configs/` 路径都以完整仓库为起点。

## 1. 无需模型和显卡，先看两种决策方式

使用 Python 3.10 或更新版本。推荐在独立虚拟环境中运行。

```bash
git clone https://github.com/xingxiaoyang-888/RoboChord.git
cd RoboChord
python -m venv .venv
```

Windows PowerShell 下运行 `.\.venv\Scripts\Activate.ps1`，Linux 或 macOS 下运行 `source .venv/bin/activate`。如果 PowerShell 无法激活环境，可以用 `.\.venv\Scripts\python.exe` 替代下文中的 `python`。

```bash
python -m pip install -e .
python -m robochord run tabletop --seed 7 --report runs/step.html
python -m robochord run tabletop --seed 7 --chunk 3 --report runs/chunk.html
python examples/compare.py
```

打开两份 HTML。任务都是把三个积木分拣到同色格子里。逐步模式每执行一步就重新调用策略，一共调用 6 次。分段模式每次最多规划 3 步，一共调用 2 次。两组实际都执行 6 步，区别在于获取新观测后何时重新决策。

`examples/compare.py` 还会反转选取顺序。你可以把里面的 `ReverseOrder` 换成自己的模型适配器。

### 用同一份配置运行和复现

```bash
robochord workflow configs/tabletop.yaml --check
robochord workflow configs/tabletop.yaml --out runs/sort-pair
python examples/hierarchy.py --out runs/team
```

前两条命令检查并执行一份 YAML。最后一条运行规划器、执行器和验证器，每个角色都用本地规则。打开 `runs/team/seed-7.html`，选中一次决策，可以查看哪三次调用产生了哪两个动作。验证器拒绝时，执行器的整段候选动作都会被丢弃。详见[配置指南](workflows.md)。

### 一次看懂六个可替换环节

```bash
python examples/lab.py --out runs/lab
robochord score runs/lab/lookahead/seed-7.json runs/lab/single/seed-7.json
```

[这个实验](../examples/lab.py)在自己的仿真器中运行一辆轨道小车。目标只在第一帧可见。第一种方案记住目标，分别向两个策略请求长步和短步，再调用预测模型比较走完之后的位置。第二种方案改用自定义 Harness，每次只请求短步。两种方案都通过同一个适配器把正向位移转换为反向电机指令。

打开 `runs/lab/lookahead/seed-7.html` 和 `runs/lab/single/seed-7.html`，可以跟踪节点、模型调用和实际动作。两者行程都是 7 个单位，前者用 4 个仿真步和 12 次模型调用，后者用 7 个仿真步和 7 次调用。你可以在[配置](../configs/lab.yaml)中替换组件，在 Python 里定义自己关心的测量方式。这里的模型都是可读的本地规则，便于研究决策过程。

### 自己搭建 System 2/1/0

```bash
python examples/system210.py --out runs/priority
robochord workflow configs/system210.yaml --out runs/system210
```

先打开 `runs/priority/interrupt.html` 和 `runs/priority/drain.html`，在时间轴中选择 **T2**。两次运行的模型、种子和任务相同。第一块积木放好后，System 2 把颜色优先级反转。设置 `interruptible=True` 时，System 1 丢弃剩下的两个目标并重新排序。关闭打断后，System 0 继续执行队列里的下一个目标。试着在[示例](../examples/system210.py)里把 `chunk=3` 改为 `chunk=1`，再观察两条轨迹。

想接自己的组件，可以从[离线配置](../configs/system210.yaml)开始。`harness.system2.model` 指定规划器，顶层 `model` 指定策略，`harness.system0.controller` 指定控制器。去掉整个 `system2` 字段后，原始任务直接交给策略。更多组合方式见[设计说明](design.zh-CN.md#3-决策工作流)。

## 2. 把决定权留在 Harness 里

打开 [custom_harness.py](../examples/custom_harness.py)。当夹爪为空时，Harness 请模型选积木。当夹爪已有积木时，它根据颜色直接执行放置。这样能在同一个工作流里组合推理和确定性规则。

```bash
python examples/custom_harness.py
```

程序将生成 `runs/place-by-color.html`。放置动作对应的决策应该显示模型调用数为 0。

## 3. 切换到 MuJoCo

```bash
python -m pip install -e ".[sim]"
robochord workflow configs/system210-reach.yaml --out runs/reach
```

打开 `runs/reach/seed-2.html`。在前五个控制步里，机械臂要到达的 XYZ 坐标保持不变，夹爪位置每步都在变化。对照 `System 1` 的目标和 `System 0` 的实际动作，就能看见反馈控制器如何逐步减小位移。这个例子用本地规则运行，无需模型权重和相机。

也可以在其他任务里查看原生动作和相机画面。

```bash
python -m robochord inspect pick
python -m robochord run reach
python -m robochord run pick --seed 2 --chunk 4 --rgb --report runs/pick.html
python -m robochord run hand --seed 7 --rgb --report runs/hand.html
python -m robochord run humanoid --steps 10 --trace runs/humanoid.json
```

- `pick` 用机械臂和平行夹爪将方块移动到目标附近。第一次达到环境阈值就停止，未额外检查松手后是否稳定。
- `hand` 使用指尖目标与手部运动学，示范 20 维动作。这个简单策略会在部分初始条件下失败。
- `humanoid` 运行 17 维零控制，验证接口、奖励与终止逻辑。行走策略由使用者提供。
- 无图形环境时去掉 `--rgb`。状态模式不需要图形上下文。选择 `--rgb` 会在结构化状态之外再提供相机图像。

### 用五种技能控制抓取

```bash
python examples/pick_skills.py --seed 2 --rgb --trace runs/skills.json --report runs/skills.html
```

在回放里选中 `grasp` 或 `carry`，查看一次高层选择对应哪些底层控制向量。这个例子用离线规划器在五种技能里做选择。你可以只替换 [PickPlanner](../examples/pick_skills.py)，保留同一套技能和仿真任务。

### 更换仿真器

[PyBullet](../configs/pybullet.yaml) 运行 Franka Panda 的末端到达任务。[ManiSkill](../configs/maniskill.yaml) 用 CPU 和零动作检查单环境接口。[Isaac Lab](../configs/isaaclab.yaml) 需要已安装的 Isaac Sim 和 Isaac Lab，目前只做过接口测试。各自的依赖建议安装在独立 Python 环境中，详见[后端指南](backends.md)。

## 4. 接入真正的模型

- **语言服务**。在 `run --model chat` 或 `run --model text` 后使用 `--provider` 选择 `openai`、`responses`、`anthropic`、`gemini` 或 `ollama`。模型名、地址和协议须匹配。[五种协议的示例地址](providers.md#choose-a-protocol)。
- **视觉规划**。可以让 [VisionPlanner](vision.md) 根据一张真实相机帧从技能中做选择。底层技能仍使用状态计算控制向量。
- **连续控制**。[五类 VLA 接口](vla.md) 分别对接 OpenVLA、OpenPI、SmolVLA、GR00T、Octo，具体的相机、坐标系和动作单位由权重决定。

没有在线服务时，可以用 [CPU 示例](chat.md#run-a-small-checkpoint-on-cpu) 在本地运行 SmolLM2-135M。它对剩余的候选颜色打分，`SkillHarness` 将选择展开成抓取和放置。这个任务只检验接口能否协作，所有可选颜色都是合法选择。

已有服务时可以直接使用 HTTP 适配器。

```bash
python -m pip install -e ".[chat]"
python -m robochord run tabletop --model text --base-url http://localhost:8000/v1 --chat-model my-model --steps 8 --max-calls 8 --timeout 30
```

将地址和模型名称换成你已经部署的服务。单次 `run` 命令需要密钥时通过环境变量 `ROBOCHORD_API_KEY` 提供。支持原生函数调用的模型可以把 `text` 换成 `chat`。给兼容多模态的服务传图，需额外安装仿真依赖并选择物理环境，加上 `--rgb`。调用会把任务、状态、近期动作及启用的相机图像发往该地址。

若只需要普通向量策略模板，参考 [policy_adapter.py](../examples/policy_adapter.py)。替换 `reach` 函数，做好观测预处理、动作反归一化和维度映射，返回环境使用的原生动作。示例中的函数只演示接口，没有加载训练权重。

## 5. 做一次可复现的对照

```bash
python -m robochord compare pick --seeds 2 7 --chunks 1 4 --out runs/pair
python -m robochord replay runs/pair/case-02-seed-7.json --report runs/review.html
```

打开 `runs/pair/comparison.json`，第一组是基线。第二组在相同种子下每次最多执行四步，再把最新观测交给策略。两组都使用同一个状态反馈控制器。每次对照请换一个空目录，避免覆盖已有记录。想比较不同模型或自定义 Harness，可以在 [Python 示例](experiments.md#bring-your-own-cases) 中替换工厂函数。

## 6. 怎么读结果

`model_calls` 统计通过本轮模型接口发出的调用，包含本地规则策略。`steps` 是真正调用环境的次数。`stop` 标明为什么停止，`success` 是环境提供的判定。值为 `null` 代表没有成功标记，汇总成功率时应单列。`--max-calls` 限制单回合的模型调用，下一次超额请求会在调用前触发 `call_budget`。`run --trace` 默认只保存状态，配合 `--rgb --save-images` 才保留相机帧，`--report` 输出可离线打开的 HTML。分享日志前请检查任务文本、状态和相机内容。
