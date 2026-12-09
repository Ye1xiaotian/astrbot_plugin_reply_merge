<div align="center">

<img src="https://raw.githubusercontent.com/Ye1xiaotian/astrbot_plugin_reply_merge/main/assets/logo-small.png" width="128" height="114" alt="astrbot_plugin_reply_merge logo" />

# 思维链式消息防抖（astrbot_plugin_reply_merge）

**让 Bot 像真人一样：先读完、在心里过一遍，再自然地回一条。**

[![Version](https://img.shields.io/badge/version-1.7.0-7c3aed?style=flat-square)](https://github.com/Ye1xiaotian/astrbot_plugin_reply_merge/blob/main/metadata.yaml)
[![AstrBot](https://img.shields.io/badge/AstrBot-v4.x%20(含4.30)-2563eb?style=flat-square)](https://github.com/AstrBotDevs/AstrBot)
[![License](https://img.shields.io/badge/license-MIT-10b981?style=flat-square)](https://github.com/Ye1xiaotian/astrbot_plugin_reply_merge/blob/main/LICENSE)
[![Stars](https://img.shields.io/github/stars/Ye1xiaotian/astrbot_plugin_reply_merge?style=flat-square&color=f59e0b)](https://github.com/Ye1xiaotian/astrbot_plugin_reply_merge/stargazers)

> *「希望该插件能够让你更了解一点你的伙伴。」*

</div>

---

## ✨ 效果一览

<div align="center">
  <img src="https://raw.githubusercontent.com/Ye1xiaotian/astrbot_plugin_reply_merge/main/assets/demo.svg" alt="思维链式消息防抖效果演示" width="820" />
</div>

### 为什么不一样？

| 维度 | 普通机器人 | 固定延迟防抖 | 🧠 思维链式消息防抖 |
| --- | --- | --- | --- |
| **碎句连发** | 收到一句抢答一句，答非所问 | 死等固定秒数，完整提问也傻等 | **动态判断**是否说完：说完按底线收尾，没说完继续等 |
| **内心想法** | 无 | 黑盒等待，不知道在干嘛 | **人格化内心 OS**（表里反差、带情绪潜台词，日志与 `/思维链` 可查） |
| **图文与连发** | 图文割裂、乱序排队 | 容易漏图或并发乱序 | **按真实发送顺序合并**文字与图片，多轮思考串联心境变化 |
| **正在回复时补发** | 连发两条割裂回复 | 仍可能连发两条 | **自动作废旧在途回复**，内容并入新窗口一次答完 |

---

## 🚀 核心能力

- **🧠 拟人内心 OS（不只是防抖）**：等待期间由 LLM 以当前生效人格的真实性格产生**未说出口的潜台词**（不写回复草稿、不对你客套），多轮心境变化（`→`）注入最终回复作为情绪底色；内存短期延续最近心境并在深夜/清晨或久隔重逢时自然感知时间。
- **🖥️ AstrBot WebUI「思维链剧场」与持久化**：内置纯静态前端页面（挂在 AstrBot 左侧 **扩展功能 → 思维链剧场**），以 SQLite 持久化记录机器人针对每段消息的完整内心思考过程，支持按会话查看、搜索、筛选、统计与一键清空，重启不丢失。
- **⏱️ 智能滑动合并与群聊旁听**：按「会话 + 发送者」隔离窗口，在会话 LLM 锁之外等待；群聊支持只读旁听同群其他成员插话，不拦截也不拉长计时；可选开启「已读不回」及 QQ（`aiocqhttp`）贴表情收尾。
- **🖼️ 图文统一理解**：多模态模型下，思考层与回复层都能看图；同一窗口每张图只送思考一次，图文按整条消息绑定排序与截断。
- **🛡️ 稳健兜底**：思考失败或模型超时自动无缝退回随机延迟防抖；支持按群/私聊、会话、用户精细开关；支持热重载排空与未回复消息交接。

---

## 📦 安装

1. 打开 AstrBot 管理面板 → **插件市场** → **从 URL 安装**，填入：
   ```text
   https://github.com/Ye1xiaotian/astrbot_plugin_reply_merge
   ```
2. 安装或更新后**重载插件**即可生效（无任何第三方 Python 依赖）。
3. 思考层默认沿用会话当前模型；若想更快更省，可在插件配置里给 `think_provider_id` 填一个便宜快速的模型 ID。

---

## 💬 查看内心思考（WebUI 剧场 & 自定义指令）

1. **AstrBot 网页端「思维链剧场」（推荐）**：打开 AstrBot 管理面板左侧 **扩展功能 → 思维链剧场**，即可直接查看所有私聊/群聊的持久化内心思考时间线（展示触发思考的原话、旁听插话与每轮内心 OS，不翻后端日志）。
2. **聊天自定义触发词**：默认仍支持 `/思维链`（别名 `thoughts`、`思考链`），可在插件配置 `thought_cmd_trigger` 中自由修改触发词（逗号分隔，留空可关闭聊天指令），并通过 `thought_cmd_permission` 控制查看权限（默认所有用户可用）。

> 指令前缀跟随你在 AstrBot 中配置的唤醒前缀（默认 `/`）；群聊 `@机器人` 后直接发触发词也可触发。

```text
🧠 最近一轮思考（12-04 21:03，共2轮）
📩 刚忙完，累死我了 / 晚饭还没吃呢 [表情包]
1. 再等12秒
   都九点了才忙完……语气听着还有下文，先别抢着插嘴。
2. 可以回了
   果然又没吃晚饭，每次说都不听……算了念叨重了又不高兴，换个口气问吧。
```

---

<details>
<summary><b>⚙️ 完整配置项说明（点击展开）</b></summary>

| 配置项 | 默认值 | 说明 |
| --- | --- | --- |
| `enable_thinking` | `true` | 开启思维链思考；关闭后退回纯随机延迟防抖 |
| `think_provider_id` | `""` | 思考所用模型 Provider ID，留空使用会话当前模型 |
| `think_style` | `""` | 手动覆盖思考语气；留空自动跟随当前生效人格，填写后人格原文不发给思考模型（保护隐私） |
| `think_voice` | `human` | `human`：未说出口的拟人内心 OS（推荐）；`structured`：旧版结构化分析格式 |
| `think_context` | `true` | 思考时附带最近对话记录，避免把续聊误判为新话题 |
| `min_wait` / `max_wait` | `5` / `15` | `min_wait` 为每条消息起算的硬性安静底线；`max_wait` 为等待上限与兜底随机上限（秒） |
| `max_window` | `60` | 合并窗口总时长上限（秒），到点最多补足一次 `min_wait` 即收尾 |
| `max_followups` | `10` | 回复中最多展开的后续消息条数（保留最新整条消息及其图片） |
| `forward_images` | `true` | 是否把窗口期内的后续图片/表情包一并交给模型 |
| `usage_scope` | `both` | 生效范围：`both`（全部）/ `group`（仅群聊）/ `private`（仅私聊） |
| `disabled_sessions` | `[]` | 不启用防抖的会话名单（完整 `unified_msg_origin` 或纯数字会话 ID） |
| `disabled_users` | `[]` | 不启用防抖的用户名单（QQ 号 / 平台用户 ID） |
| `discard_inflight` | `true` | 正在生成回复时用户又发新消息，自动作废旧回复并合并答一次（**流式输出场景请关闭**） |
| `group_ambient` | `true` | 群聊等待期间只读旁听同群其他成员插话，不拦截对方也不延长当前等待 |
| `allow_ignore` | `off` | 是否允许遇到纯水话/结束语时已读不回：`off`（关闭）/ `group`（仅群聊）/ `both`（全部） |
| `ignore_react` | `false` | 配合 `allow_ignore`，在 QQ（`aiocqhttp`）上已读不回时顺手给最后一条消息贴表情 |
| `thought_cmd_trigger` | `思维链,thoughts,思考链` | 自定义查看思维链的聊天触发词（逗号分隔多个）；留空则关闭聊天指令 |
| `thought_cmd_permission` | `all` | 聊天指令权限：`all`（所有用户，默认）/ `admin`（仅管理员）/ `private`（仅私聊）/ `off`（关闭） |
| `thought_history_limit` | `300` | SQLite 持久化的思维链最大条数（超出自动清理旧记录；`0` 为仅内存不落盘） |

</details>

<details>
<summary><b>🔍 工作原理与注意事项（点击展开）</b></summary>

### 工作流程
```mermaid
flowchart LR
    A["用户连发消息 / 图片"] --> B["领队开窗（会话锁外）"]
    B --> C{"内心思考（内心 OS）"}
    C -- "wait N 秒" --> D["安静期滑窗等待<br/>新消息并入窗口"]
    D --> C
    C -- "reply / 到时收尾" --> E["情绪轨迹 + 合并消息注入"]
    E --> F["人格模型统一回复一次"]
```

### 使用注意
- **平台兼容**：适配 AstrBot v4.x（含 4.30 新版人格与 Agent 配置），支持 aiocqhttp（QQ/NapCat）、微信等全平台；QQ 官方机器人建议将 `max_window` 控制在 `120` 秒以内。
- **群聊与指令**：群聊中窗口期内同一用户未 `@` 的续发会自动并入；窗口期内发送的 `/指令` 与其他成员发言不受影响。
- **附件支持**：图片/表情包支持多模态直看（单轮思考最多 4 张）；语音、视频、文件、合并转发会以 `[语音消息]` 等占位符并入。
- **成本与限流**：单窗最多思考 10 轮，全局并发思考限制 3 路；任意思考失败均自动降级为随机防抖。
- **重载与排空**：1.5.1+ 禁用或重载插件会自动停止接收新合并并等待已接收请求完成，避免丢失窗口内容。

</details>

---

## 🤝 贡献与协议

欢迎提 Issue 和 PR，任何关于拟人体验的想法都可以一起交流！

[MIT License](https://github.com/Ye1xiaotian/astrbot_plugin_reply_merge/blob/main/LICENSE)
