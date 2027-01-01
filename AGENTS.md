# AGENTS.md — 项目架构与维护红线

本文件为 `astrbot_plugin_reply_merge`（思维链式消息防抖 & 网页端「内心剧场」）的项目级工程规范。凡在本仓库进行重构、修复或新增功能，均须严格遵守。

## 1. 模块分层架构（严格单向依赖 DAG）

```text
Layer 0 (叶子层):   utils.py, web_api.py
Layer 1 (基础层):   store.py (<- utils), window.py (<- utils), proactive.py (<- utils), memory.py (<- utils)
Layer 2 (组装层):   thinking.py (<- utils, window)
Layer 3 (宿主入口): main.py (<- utils, store, web_api, window, thinking, proactive, memory)
```

- `utils.py`：共享纯函数底座（UTF-8 清洗、`<think>` / 括号剥离、提示词防注入转义、安全数值解析、通用 AstrBot 管线事件判定）。
- `web_api.py`：WebUI API 参数/JSON 读取（兼容 AstrBot 4.30+ 原生 `astrbot.api.web.request` 与 Quart）及路由注册 / `terminate()` 按实例安全反注册。
- `store.py`：`ThoughtHistoryStore`（SQLite WAL、主动/常规配额隔离）及纯内存聚合/检索/活跃度辅助函数。
- `window.py`：`BufferedMessage`、`MergeWindow`、`Verdict`、`parse_verdict`、思维链格式化与指令触发词匹配。
- `thinking.py`：思考系统提示词、旧版注入标记清洗（`scrub_legacy_injected_markers`）、时间感知/晚回上下文及思考 prompt 构建。
- `proactive.py`：独立主动找人聊巡检（`ProactiveManager`）。
- `memory.py`：私聊主观内心手账（`InteractionMemoryManager`），管理相处印象、未完话头与跨插件只读桥接。
- `main.py`：`ReplyMergePlugin(Star)` 宿主编排、生命周期、热重载未答消息交接（`_reply_merge_handoff`）及向后兼容符号重导出。
- 静态与配置资产：`_conf_schema.json`、`metadata.yaml`、`logo.png`、`assets/demo.svg`、`views/thoughts/index.html`。

严禁底层模块反向导入 `main.py` 或制造循环依赖。所有非 `main` 子模块必须显式声明字面量 `__all__`，跨模块导入与调用只能使用对方 `__all__` 中的契约符号。

可选功能模块（如 `proactive.py`）通过 `@runtime_checkable` `Protocol`（例如 `ProactiveHost`）与宿主交互，只依赖公开属性/方法（如 `is_closing`、`think_gate`）；`main.py` 对可选模块的启动与停止必须做好异常隔离（`_start_proactive_safe`、`terminate()` 内独立捕获），确保可选功能故障不会拖垮核心防抖或阻止路由反注册与数据库关闭。

## 2. AstrBot 4 条不可碰红线

1. **所有 `@filter.*` 事件钩子必须直接定义在 `main.py` 的 `ReplyMergePlugin(Star)` 类体上**
   - AstrBot 核心 `star_handler.py` 按 `handler_module_path == "data.plugins.astrbot_plugin_reply_merge.main"` 匹配绑定实例 `self`；将装饰器拆到其他 `.py` 或 Mixin 会导致加载/运行异常。
2. **日志必须且只能使用 `from astrbot.api import logger`**
   - 严禁在仓库内任何 `.py` 文件中出现 `import logging`、`from logging ...`、`getLogger()` 或 `print()`，否则会被 AstrBot 官方插件市场审查拦截。
3. **子模块必须支持包内相对导入（热重载与日志路由依赖）**
   - 使用 `if __package__: from .<mod> import ...`，并保留 `else:` 下的 `_load_sibling` 独立加载兼容分支与 `main.py` 顶层符号重导出。
4. **保留根目录 `logo.png` 与单文件 `views/thoughts/index.html`**
   - AstrBot Dashboard 硬编码读取插件根目录 `logo.png` 作为图标；`views/thoughts/index.html` 保持零外部 CDN 的单文件内联结构以兼容不同版本的页面加载与离线测试。

## 3. 通用多插件共存规范

- **严禁针对特定第三方插件名做硬编码特判**；一切豁免与协调必须遵循 AstrBot 核心通用协议。
- 保持 `collect_followup` 为低优先级（`priority=-100`），确保所有 `priority >= 0` 的插件先运行；被动非发送监听仍允许正常连发防抖合并。
- 保持对以下事件的豁免：`CommandFilter`、`CommandGroupFilter`、`RegexFilter`、`UIActionFilter`、`ButtonActionFilter`、已 `is_stopped()` / `_has_send_oper` / `get_result() is not None` / `call_llm` 事件、`UIInteraction` / `ButtonInteraction`、活跃 `SessionWaiter`、`AgentWakeupEvent` / `_subagent_wakeup`，以及带 `_plugin_id` 的插件自发 `ProviderRequest`（注意：AstrBot 4.30+ 会在 `OnLLMRequestEvent` 前给原生请求写入 `_plugin_id=None` 的 `provider_request` extra，判断时务必区分）。
- 保持 `drop_stale_reply` 为高优先级（`priority=100`），在清空 `resp.completion_text = ""` 前同步置空 `resp.result_chain = None`，防止过时回复流入其他插件的 `on_llm_response`。
- `terminate()` 必须仅反注册本实例在 `context.registered_web_apis` 中的路由，保留兄弟插件路由。

## 4. 仓库清洁与外部安检门

- **禁止**在本插件仓库内提交或遗留 `tests/`、`test_*.py`、`*_test.py`、`__pycache__/`、`*.pyc` 或运行时 `data/` 目录。
- 运行任何导入 AstrBot 的 Python 脚本时，必须将工作目录（CWD）切到仓库外的隔离目录，并启用 `PYTHONDONTWRITEBYTECODE=1` / `python -B`（避免在仓库或盘符根目录生成 `data/`）。
- 修改任何代码后，务必在同级伴生测试目录运行一键体检脚本（含静态合规、架构隔离门禁 `check_arch.py` / `test_arch_isolation.py`、多插件共存 E2E、全套回归/盲测与 Playwright 校验）：
  ```powershell
  powershell -ExecutionPolicy Bypass -File "..\astrbot_plugin_reply_merge_tests\run_all.ps1"
  ```
  全部通过且无残留后再同步运行目录、发版或提交。新增功能或修复缺陷时，同步在伴生测试套件补充回归用例。
- 文档（`README.md`、`CHANGELOG.md`）保持通俗易懂的日常中文表述；新增配置项需同步更新 `_conf_schema.json` 与 `README.md`。
