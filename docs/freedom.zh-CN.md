# 具身智能体的六项设计自由

[English](design.md) · [总体设计](design.zh-CN.md) · [实验源码](../examples/freedom.py)

两套智能体执行了完全相同的六个动作，都调用了三次模型。其中一套可以根据实际抓取结果决定把积木放到哪里，另一套在抓取前就已经做出了决定。从回放中的**决策边界**可以看出区别。

## 复现实验

在项目根目录运行以下命令。需要 Python 3.10 或更高版本。安装基础包后，实验可在 CPU 上离线运行。

```bash
python -m pip install -e .
python examples/freedom.py --out runs/freedom
```

请选择空目录。[实验脚本](../examples/freedom.py)固定任务、随机种子 7、八步动作预算和八次模型调用预算，生成一份基线和五份单变量对照，每份都包含 JSON 轨迹和独立的 HTML 回放。第六项设计自由是评价方式，在智能体关闭后直接读取已保存的轨迹，结果写入 `comparison.json`。

| 记录 | 相对基线的改动 | 动作步数 | 决策次数 | 模型调用 | 首次抓住薄荷色积木的步序 |
| --- | --- | ---: | ---: | ---: | ---: |
| `baseline` | 每步调用一次模型 | 6 | 6 | 6 | 1 |
| `model` | 优先选择可见列表中的最后一块 | 6 | 6 | 6 | 5 |
| `architecture` | 决策图把放置交给规则处理 | 6 | 6 | 3 | 1 |
| `harness` | 每次同时提交抓取和放置动作 | 6 | 3 | 3 | 1 |
| `embodiment` | 观测和指令双向交换两个颜色通道 | 6 | 6 | 6 | 1 |
| `simulation` | 让第一次抓取落空 | 7 | 7 | 7 | 2 |

并排打开 `architecture.html` 和 `harness.html`。前者的 **D2** 读取夹爪实际抓到的颜色，沿 `route → release` 执行放置，无需再调用模型。后者在 **D1** 就提交了两个动作。两份轨迹都保留了抓取后的观测，只有前者在决定放置位置时用到了这份反馈。

## 各项选择的接口

```mermaid
flowchart LR
    M["1 · 模型"] -->|候选方案| G["2 · 决策图"]
    G -->|动作计划| H["3 · Harness"]
    H -->|调用| M
    H -->|动作| E["4 · 本体适配"]
    E -->|原生指令| S["5 · 仿真环境"]
    S -->|传感数据| E
    E -->|观测| H
    H -.-> R[("实验记录")]
    S -.-> R
    R --> V["6 · 离线评价"]
```

图中用决策图控制分支。自定义 Harness 可以直接实现分支逻辑，本体适配层也可以省略。实验结束后，评价函数可以反复读取同一份记录。

[`Agent(model, harness, env)`](../src/robochord/runtime.py) 连接三个 [Python 协议](../src/robochord/contracts.py)。六项设计自由分布在决策与执行的不同环节。

| 选择 | 接口约定 | 可以继续修改的地方 |
| --- | --- | --- |
| 模型 | `propose(request)` 返回对应 Harness 能理解的结果。本例返回动作列表。 | 用[本地策略](../examples/policy_adapter.py)替换 `LastBlock`。 |
| 架构 | 决策图的边决定信息交给哪些组件。分支可以跳过模型调用。 | 修改 [graph.yaml](../configs/graph.yaml) 中检查 `held` 的分支。 |
| Harness | `decide(turn, model)` 返回一段动作。Harness 决定何时请求模型、提交几步以及何时处理反馈。 | 在 MuJoCo 中对比[逐步决策](../configs/scene.yaml)和[分段决策](../configs/scene-chunked.yaml)。 |
| 机器人形态 | `tools`、`observe`、`act` 在策略和仿真器之间转换接口。每个策略动作对应一个原生步。 | 在[机器人接口实验](../examples/embodiment.py)里对照 `action` 和 `native_action`。 |
| 仿真器 | `reset` 和 `step` 定义初始条件、状态变化和终止规则，还需声明 `tools` 并实现 `close`。 | 在[仿真场景](../assets/README.zh-CN.md)中更换材质或机器人。 |
| 评价 | 每个指标独立读取一份轨迹副本，返回有限数值或 `None`。 | 对已有轨迹[重新评分](evaluation.md)。 |

自定义指标从第 1 步开始，记录夹爪第一次真正抓住原生环境中薄荷色积木的时刻。在 `embodiment.json` 中，策略看到珊瑚色，原生指令指向薄荷色。在 `simulation.json` 中，第一次指令已经指向薄荷色，夹爪却仍然空着。评分函数会同时检查原生指令和动作后的观测。[回归测试](../tests/test_freedom.py)直接读取保存的轨迹核对这些差异。

这组数据来自符号分拣任务和确定性规则。颜色通道交换仅验证接口转换。迁移到物理仿真器时，需要核对动作单位、坐标系、反馈频率和目标判据。即使随机种子相同，不同环境的动力学仍可能有差异。详见[配对实验](experiments.md)。
