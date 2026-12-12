# 仿真资产库

[English](README.md) · [机器人来源与许可](robots.md) · [场景配置](../configs/scene.yaml) · [任务模板](../src/robochord/assets/templates)

把同一个任务交给不同的 Harness，或者保持智能体不变，只换物体、接触材质和环境。下面四张图均由 MuJoCo 相机渲染。

| 工作台 · Panda | 厨房 · 夹爪搬运 |
| :---: | :---: |
| ![工作台上的机械臂](workbench.png) | ![夹爪搬运罐头](kitchen.png) |
| **办公室 · 抽屉** | **仓库 · 积木堆叠** |
| ![打开的抽屉](office.png) | ![夹爪提起积木](warehouse.png) |

## 第一次实验

在项目根目录执行以下命令。只浏览、检查配置或导出时，基础包就够用。

```bash
python -m pip install -e ".[sim]"
robochord assets --library
robochord assets --library --export runs/library
robochord workflow runs/library/workflows/insert.yaml --check
robochord workflow runs/library/workflows/insert.yaml --out runs/insert
```

打开 `runs/insert/seed-7.html`，查看夹爪什么时候接触插销、插销何时离开桌面、落入孔座后由什么支撑。需要相机画面时，运行前把配置中的 `rgb` 改为 `true`。每次实验选一个新的输出目录。

导出包内的 `library.json` 是完整索引。`scenes/` 提供 15 个 MuJoCo 场景，`objects/` 里有 12 套单物体 MJCF 和 URDF。`templates/` 是独立的场景定义，`workflows/` 里的 9 份 YAML 已包含模型、Harness、场景和评价配置，可以直接编辑运行。这些文件分别保存导出时的内容，修改其中一份不会自动改写其他文件。

## 先换决策方式，再换物体

```bash
robochord workflow configs/scene.yaml --out runs/one
robochord workflow configs/scene-chunked.yaml --out runs/three
```

两次都用双指夹爪把橙色方块叠到蓝色长方体上。第一份配置每一步都问模型，第二份每次取三个动作。打开两个 `seed-7.html`，对照动作轨迹和模型决策时刻。然后在导出的 `workflows/pick-place.yaml` 里调整物体、质量、桌面和任务目标。下面是一份可以单独运行的工作流。

```yaml
model: {provider: demo}
harness: {type: stepwise}
environment:
  backend: scene
  rgb: false
  scene:
    stage: kitchen
    robot: gantry
    surface: wood
    camera: detail
    objects:
      - {name: tin, asset: can, xy: [-0.16, -0.10], material: polymer, mass: 0.32}
    fixtures:
      - {name: button, asset: switch, xy: [0.26, 0.17]}
    task: {type: pick-place, targets: {tin: [0.16, -0.07]}}
evaluation: {seed: 7, max_steps: 40}
```

| 类别 | 可用内容 | 注意事项 |
| --- | --- | --- |
| 布景 | `workbench`、`kitchen`、`office`、`warehouse` | 桌面和地面参与碰撞，背景家具用于视觉观察 |
| 物体 | [12 个食品和包装](README.md#tabletop-objects)，以及 `cube`、`brick`、`peg`、`puck` | 视觉网格来自 Kenney CC0 食品包，几何零件由项目生成 |
| 机器人 | `gantry`、`panda`、`shadow-hand`、`ur5e`、`fetch`、`humanoid` | 前四种能组合桌面，后两种沿用原生环境 |
| 关节组件 | `drawer`、`cabinet`、`faucet`、`switch` | 用滑轨或铰链模拟。水龙头只模拟阀杆转动 |
| 接触材质 | `wood`、`rubber`、`steel`、`polymer`、`felt`、`ice` | 改变摩擦和接触响应。研究低摩擦时可把桌面和物体同时设为 `ice` |
| 任务 | `push`、`pick-place`、`stack`、`insert`、`sort`、`actuate` | 前五类由夹爪接触物体，最后一类用执行器直接驱动指定关节 |

各实例用唯一的英文小写名称。桌面长宽为 1.20 × 0.80 米，中心为原点，Z 轴朝上。`xy` 给出水平位置，`yaw` 使用弧度，质量单位是千克。相机选项为 `overview`、`top` 和 `detail`。夹爪 X、Y 行程分别为 ±0.42 米和 ±0.28 米，指垫中心 Z 范围为 0.018 到 0.29 米。夹掌和指垫参与碰撞，机架用于显示。物理参数是仿真预设值，默认布局不随随机种子变化。配置检查会校验引用和字段，可达性及摆放间隙仍要在仿真中验证。

## 接入自己的策略

[SceneEnv](../src/robochord/envs/scene.py) 兼容原来的 `Agent` 和 Harness。每秒接收四次 `control(values)`，输入顺序见 `channels`，每项范围为 [−1, 1]，线性映射到 `ranges` 中的原生执行器范围。每个动作先用 0.20 秒平滑调整目标，再保持 0.05 秒。初始观测带有场景配置，后续可读取 `qpos`、`qvel`、物体位置、关节把手位置、抬升记录和接触对。两次观测之间的短暂接触可能不会出现在记录中。

[演示策略](../src/robochord/models/scene.py)从初始状态生成路点，适用于路径畅通、抓取方向对齐的场景，推移沿 X 轴。修改布局后可以换自己的策略。四个关节模板直接控制组件，不能据此判断机械臂是否学会了开抽屉。

```python
from robochord import Agent, Stepwise
from robochord.assets.scenes import scene_spec
from robochord.envs.scene import SceneEnv
from robochord.models.scene import ScenePolicy

spec = scene_spec("stack")
spec["stage"] = "office"
env = SceneEnv(spec)
with Agent(ScenePolicy(), Stepwise(), env) as agent:
    episode = agent.run(env.task, seed=7)
episode.report("office.html")
```

要直接编辑 MuJoCo 模型，调用 `robochord.assets.scenes.scene_xml(spec)`。龙门夹爪使用 `home` 关键帧启动。Panda、Shadow Hand 和 UR5e 用 `reset_robot` 设置初始姿态，控制器由研究者提供。[Panda 推砖](../examples/panda_push.py)展示了用关节路点控制指尖接触。第三方机器人由本机依赖提供，UR5e 需要[指定本地 Menagerie 目录](robots.md#supply-the-ur5e-files)。组合场景目前仅用于 MuJoCo，PyBullet 的 URDF 覆盖 12 个食品物体。
