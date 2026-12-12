# 分享一个 Workflow

[English](sharing.md) · [工作流参考](workflows.md) · [元数据规范](workflow-card.schema.json) · [RoboChord Hub](https://github.com/xingxiaoyang-888/RoboChord-Hub)

每次投稿聚焦一个可复现的设计选择。写清楚改了什么、哪些条件保持不变，以及读者可以在回放的哪一步看到差异。

## 从一份配置开始

在 RoboChord 仓库根目录安装当前版本，生成投稿草稿。下面的离线决策图让模型选择要抓取的积木，再用规则放置手中的积木。

```bash
python -m pip install -e .
robochord share init configs/graph.yaml drafts/feedback-sort --title "根据反馈分拣" --author "示例实验室" --summary "模型负责选取积木，规则根据抓取结果执行放置。" --profile core --tag graph --tag tabletop
robochord share check drafts/feedback-sort
robochord workflow drafts/feedback-sort/workflow.yaml --out runs/feedback-sort
```

打开 `runs/feedback-sort/seed-7.html`。第一次决策调用了选取策略，第二次决策直接放置手中的积木，省去一次调用。编辑草稿中的 README，补充对照条件、实际观察、依赖版本、测试使用的 RoboChord 提交及局限。把示例作者改为自己的公开署名。

改编已有工作流时，创建草稿的命令末尾加上 `--derived-from parent-id`，保留原作 ID，在 README 中注明来源和改动。按照 [Hub](https://github.com/xingxiaoyang-888/RoboChord-Hub) 的贡献指南提交新目录。

## 投稿格式 v1

目录名就是工作流 ID。使用新目录或空目录，只放以下三个非空 UTF-8 常规文件，禁止符号链接、子目录及附加文件。

| 文件 | 上限 | 内容 |
| --- | ---: | --- |
| `card.json` | 16 KiB | 检索、署名和来源信息 |
| `workflow.yaml` | 128 KiB | 含固定种子与步数预算的完整[工作流](workflows.md) |
| `README.md` | 128 KiB | 设计、实验条件、复现步骤、观察结果和局限 |

[元数据规范](workflow-card.schema.json)列出必填字段和长度限制。ID 和标签使用小写英文字母与数字，单词间用一个连字符。填写 1 到 8 个不重复的标签。可选的 `derived_from` 必须指向另一个工作流 ID。只投稿有权按 MIT 许可分享的内容。

```json
{
  "schema_version": 1,
  "id": "feedback-sort",
  "title": "根据反馈分拣",
  "author": "示例实验室",
  "summary": "模型负责选取积木，规则根据抓取结果执行放置。",
  "license": "MIT",
  "profile": "core",
  "tags": ["graph", "tabletop"]
}
```

在 `evaluation` 中指定 `seed`（可与 `episodes` 一起使用）或 `seeds`，合计最多 100 轮。明确设置 `max_steps`，取值范围为 1 到 10,000。录制文件和运行产物放在投稿目录之外。

| 依赖类型 | 环境 | 运行条件 |
| --- | --- | --- |
| `core` | `tabletop` | 安装基础包后即可离线使用 |
| `sim` | `mujoco` 或 `scene` | 安装 `sim` 扩展。启用 RGB 还需要渲染环境 |
| `external` | 框架支持的任意后端 | 说明所需外部依赖、资源与可信的本地绑定 |

`core` 和 `sim` 仅使用对应环境支持的 `demo` 或 `zero`，并使用内置控制器、Harness 和指标。依赖远程接口、本地工厂、自定义指标、视频录制、UR5e 文件或其他可选后端时，请选 `external` 并在 README 里写清准备步骤。代码、权重与凭据留在投稿目录之外。

## 运行前检查

`robochord share check PATH` 检查文件布局、元数据、YAML 结构、依赖类型与运行预算，通过后返回元数据。检查会拦截部分常见的凭据格式，包括注释中的可疑内容。检查期间不会执行投稿、请求模型服务或加载权重。它无法保证发现所有密钥、验证外部依赖及物理效果，或判断研究结论是否成立。运行前请阅读实际文件，尤其要确认哪些服务会接收观测数据和 API 凭据。

Python 用户可以从 [robochord.sharing](../src/robochord/sharing.py) 导入 `check_bundle(path)` 和 `create_bundle(...)`。
