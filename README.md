# ChatAgent

代码仓库：<https://github.com/Qimin12/ChatAgent>

不依赖 LangGraph 等现成 Agent 框架，用 Python + SQLite 自己实现的**最小可用 Agent Runtime**。

模型负责决定「直接回答还是调用工具」；Runtime 负责主循环、上下文、工具校验、轮次上限、
重试、终端状态、会话隔离与持久化、摘要压缩和 Trace。规则以 `docs/验收说明.md` 为准。

配套文档：[验收说明](docs/验收说明.md) · [AI Prompt 与问题解决记录](docs/AI-Prompt与问题解决记录.md) · [最终验收核对](docs/最终验收核对.md)

## 已实现的能力

- **Session 与 Run 分离**：Session 是可以长期继续的对话；Run 是其中一次请求的完整执行循环。
- **模型原生工具调用**：DeepSeek / OpenAI 兼容 Chat Completions 接口，返回结构化的
  `FinalAnswer` 或 `ToolCallBatch`，不用 ReAct 文本加正则。
- **四个工具**：`calculator`（ast 安全求值，绝不 `eval`）、`search`（**固定语料的 mock 搜索，
  不联网**）、`weather`（**固定 mock 数据，不是真实天气**）、`todo`（增、查、改、完成/恢复、
  删除，真正持久化，按 Session 隔离）。
- **硬性轮次上限**：同一模型响应里的多个工具调用合计 1 轮；用满后只做一次禁工具的收尾调用。
- **SQLite 持久化**：会话、Run、按顺序的消息、待办、摘要指针、每次 Run 的完整 Trace。
- **上下文预算与基础版摘要压缩**：保留最近若干完整轮次原文，更早的进摘要；摘要失败会降级。
- **可靠性**：超时/限流/5xx 有限重试；API Key 错误不重试；工具异常、超时、坏参数都变成
  结构化失败结果，不让服务崩溃。
- **默认测试完全离线、确定**：Runtime 可注入按剧本返回的假模型；真实模型测试默认跳过。

第一版不做：向量数据库、多 Agent、长期用户画像、复杂 RAG、流式输出、插件市场。

## 快速开始

需要 Python 3.10+（开发环境 3.12）。

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 复制配置模板，然后填写 .env 中的 DEEPSEEK_API_KEY（其余字段已有默认值）
Copy-Item .env.example .env

python -m chatagent          # 交互式命令行
python -m chatagent.web      # 最薄网页界面：http://127.0.0.1:8000
python -m pytest             # 全部离线测试，不需要 API Key
python demo.py               # 假模型 + calculator 的离线演示
```

不填真实 Key 也能运行 `python demo.py` 和 `python -m pytest`。

## 配置：全部在 `.env` 里

配置读取只发生在 `chatagent/config.py`，使用 **python-dotenv 的 `dotenv_values`**（项目里没有
手写的 env 解析器，也没有 `envfile.py`）。`load_settings()` 读取 `.env`，同名系统环境变量优先；
`.env` 已在 `.gitignore` 中。非法取值会抛出带环境变量名的 `SettingsError`，**不会打印任何配置值**。

复制 `.env.example` 为 `.env` 后按需修改；把新字段补进已有的 `.env` 也同样可用。所有字段如下
（默认值与代码里的 `Settings` 一致）：

| 变量 | 默认值 | 说明 |
|---|---|---|
| `DEEPSEEK_API_KEY` | 空（真实模型必填） | API Key。留空时 `build_service()` 抛 `ModelConfigError` 并提示配置 |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | OpenAI 兼容接口地址 |
| `DEEPSEEK_MODEL` | `deepseek-chat` | 模型名 |
| `MODEL_TEMPERATURE` | `0.0` | 采样温度（0~2） |
| `MODEL_MAX_OUTPUT_TOKENS` | `1024` | 每次模型调用的最大输出 token |
| `MODEL_TIMEOUT_SECONDS` | `60` | 单次模型请求超时 |
| `MODEL_MAX_RETRIES` | `2` | 可重试错误的重试次数（不含首次） |
| `MODEL_RETRY_BACKOFF_SECONDS` | `1.0` | 退避基数，指数增长（0 表示不等待） |
| `MAX_TOOL_ROUNDS` | `6` | Runtime 硬性执行的工具循环轮次上限 |
| `CONTEXT_MAX_CHARS` | `24000` | 单次请求消息的硬上限（字符近似 token） |
| `CONTEXT_RESERVED_CHARS` | `8000` | 为输出、工具定义、本轮工具结果预留的空间 |
| `KEEP_RECENT_TURNS` | `4` | 保留最近多少个完整历史轮次的原文 |
| `SUMMARY_MAX_CHARS` | `2000` | 摘要最大字符数（生成后也会截断） |
| `SUMMARY_INPUT_MAX_CHARS` | `12000` | 生成摘要时喂给模型的旧历史字符上限 |
| `TOOL_TIMEOUT_SECONDS` | `5` | 工具执行超时（默认值，可被工具注册项覆盖） |
| `TOOL_OUTPUT_MAX_CHARS` | `2000` | 单条工具结果字符上限（超出变成截断 JSON） |
| `DATABASE_PATH` | `data/chatagent.db` | SQLite 文件路径 |
| `SYSTEM_PROMPT` | 见 `.env.example` | 系统规则（一行） |
| `CHATAGENT_RUN_REAL_MODEL` | `0` | 设为 `1` 才启用可选的真实模型测试（会计费） |

命令行入口支持 `--env-file` 指定别的配置文件、`--session` 选择初始会话、`--trace` 每次回复后打印 Trace：

```powershell
python -m chatagent --env-file .env --session window-1 --trace
```

## 目录结构

| 文件 | 职责 |
|---|---|
| `chatagent/config.py` | `Settings`、`load_settings`：python-dotenv 读取 `.env` 并校验 |
| `chatagent/types.py` | 内部 `Message`、`ToolCall`、`FinalAnswer`、`ToolCallBatch`、`ModelClient` 协议 |
| `chatagent/errors.py` | 模型/工具/配置/存储的异常分类（可重试与否） |
| `chatagent/tools.py` | 工具注册表、`ToolSpec`、`ToolContext`、JSON Schema 校验 |
| `chatagent/calculator.py`、`search.py`、`weather.py`、`todo.py` | 四个内置工具（todo 从 `ToolContext` 取会话 ID） |
| `chatagent/storage.py` | SQLite：sessions / runs / messages / todos / summaries，单连接 + 可重入锁 |
| `chatagent/context.py` | 上下文前缀构建、摘要压缩、摘要指针、失败降级 |
| `chatagent/budget.py` | 字符预算估算与兜底裁剪（保持 JSON 合法、工具调用/结果成对） |
| `chatagent/runtime.py` | 自实现主循环：校验、执行、重试、回填、终止原因、Trace |
| `chatagent/sessions.py` | `SessionService`：会话管理、同会话排队、Run 落库 |
| `chatagent/deepseek.py` | 唯一的真实模型适配层，SDK 异常翻译；不读 `.env`、不重试 |
| `chatagent/fake_model.py` | `ScriptedModel`：默认测试用的剧本假模型 |
| `chatagent/bootstrap.py` | `build_default_registry` / `build_service` 装配 |
| `chatagent/cli.py` | 命令行入口（只做输入输出） |
| `chatagent/web.py` + `chatagent/web/` | 标准库 http.server 提供的最薄网页界面：会话切换、聊天、待办、Trace |
| `chatagent/trace.py`、`text.py` | Trace 结构与日志/摘要预览工具 |
| `demo.py`、`demo_real.py` | 离线演示 / 真实模型演示 |
| `tests/` | 离线自动化测试；`test_real_model.py` 为可选真实测试 |

## 一次 Run 的流程

```text
用户输入
  → SessionService 取该 Session 的锁，创建 Run、记录 Trace run_started
  → ContextManager 构建上下文（必要时先压缩历史）
  → Runtime 调模型（有限重试）
      ├─ FinalAnswer → 保存消息，Run 正常结束
      └─ ToolCallBatch
            → 按注册表查工具名 → JSON Schema 校验参数 → 执行（超时/输出限制）
            → 成功/失败都规范成一条 tool 结果，回填进当前 Run 上下文
            → 未达 MAX_TOOL_ROUNDS：回到模型调用
            → 已用满：再做一次不带 tools 的收尾调用
                  ├─ 给出最终答复 → 结束
                  └─ 仍要求调工具 / 格式错误 / 调用失败 → 步数耗尽结束
  → 原子写入 runs（答案、终止原因、Trace）与 messages → 释放 Session 锁
```

终止原因（都会写入 `runs.termination_reason` 和 Trace 的 `run_finished`）：

| 终止原因 | 含义 |
|---|---|
| `final_answer` | 模型给出最终答复 |
| `max_steps_final_answer` | 达到轮次上限后的收尾调用给出最终答复 |
| `max_steps_exhausted` | 已用满轮次且收尾调用仍要求工具 / 无法解析 / 调用失败，答复固定为「本轮执行步数已用完」 |
| `model_error` | 超时、限流、临时服务错误重试后仍失败，或不可重试的模型请求错误 |
| `config_error` | API Key 缺失（启动时报告）或无效/无权限（运行中终止）；**不重试** |
| `internal_error` | 未预期的内部异常（防御性兜底，会话仍可用） |

其他约定：

- 模型输出格式错误、空的最终答复、空的工具调用批次：把错误反馈给模型并**消耗一轮**，不终止 Run。
- 未知工具、参数不合法：和工具异常一样返回结构化失败结果 `{"ok": false, "error": ...}`，照常进入下一轮。
- 超时/限流/5xx/连接错误：按 `MODEL_MAX_RETRIES` 指数退避重试；`ModelConfigError`、`ModelRequestError`、
  `ModelFormatError` 不重试。
- 工具异常不终止 Run；工具结果过长会截断成合法 JSON：`{"ok": true, "truncated": true, "preview": "..."}`。
- 工具调用 ID 为空或重复时，Runtime 会重新编号，保证协议要求的唯一性并记录 Trace。
- `deepseek-reasoner` 的 `reasoning_content` 只在当前 Run 内存中的工具循环里回传，不落库、不进长期记忆。

## 记忆：何时召回、放在哪里、什么进摘要、什么永远不进

### 每次调用模型的固定顺序

**系统规则 → 历史摘要 → 最近若干完整历史轮次（原文）→ 当前用户输入 → 当前 Run 已经产生的工具调用与结果**

- 工具定义走模型接口单独的 `tools` 参数，不和聊天历史混在一起。
- 这个顺序固定由 `ContextManager.build()` + `AgentRuntime.run()` 拼出，**不是**把数据库全部历史直接塞进去。
- 历史摘要以 `[历史摘要] …可能有遗漏；需要准确信息时请调用工具核对…` 的标注接在系统规则后面。
- 当前 Run 的工具调用/结果产生后立即追加，下一步模型调用就能看到（带工具追问因此成立）。

### Memory 的三个召回时机

1. **新请求开始时**：读取本 Session 的摘要指针、旧摘要和指针之后的完整轮次，构造第一次调用的上下文。
2. **每次工具结果返回后**：把 `assistant(tool_calls)` 与 `tool` 结果追加到当前 Run 末尾，下一次模型调用立刻可见。
3. **历史超过预算时**：在构建上下文前，把已完成的旧轮次连同旧摘要压成新摘要。

### 什么信息进摘要，什么永远不进

| 信息 | 处理方式 |
|---|---|
| 当前用户输入 | 当前 Run 每一步都需要 |
| 当前 Run 的工具调用与结果 | 产生后立即加入 |
| 以前的任务、约束、最终答复 | 最近 `KEEP_RECENT_TURNS` 个完整轮次保留原文，更早的进摘要 |
| 重要的工具结果（待办 ID/名称等） | 随其所在轮次进入摘要；**待办真实状态仍以数据库为准**，模型需要时调 `todo` 查询 |
| 简短决策说明 / `reasoning_content` | 只在 Trace 里保存短预览；不作为长期记忆注入后续上下文 |
| 未知/失败的模型输出反馈 | 只在当前 Run 里作为纠错消息存在，随该 Run 的完整轮次处理 |
| Trace、系统日志、API Key、完整认证头、其他 Session 的内容 | **永远不进模型上下文**（其他 Session 连消息都不会被读到） |

### 基础版摘要压缩

- **两个触发条件**：未摘要的完整轮次多于 `KEEP_RECENT_TURNS`，或原文放不进「提示词预算」。
- **提示词预算** = `CONTEXT_MAX_CHARS - CONTEXT_RESERVED_CHARS`。预留给输出、工具定义与本轮工具结果；
  构建历史时保守地按「摘要最多占 `SUMMARY_MAX_CHARS`」来估算可保留的轮次数。
- **摘要指针**：`summaries` 表保存最新摘要及 `through_message_id / through_run_id`（已摘要到哪条消息）。
  下次只读取指针之后的新轮次，并把旧摘要一并交给摘要模型，**不会每轮重读、重总结全部历史**。
- **切口只落在完整轮次之间**：按 `runs` 分组，摘要旧前缀、保留新的完整后缀，绝不拆开一次工具调用与它的结果。
- **单次 Run 内不压缩**：用工具输出限长 + 最大轮次控制；压缩只处理已完成的旧轮次。
- **原始消息仍然完整保存在 `messages` 表**；压缩只影响模型看到的上下文视图。
- **摘要失败会降级**：模型报错 / 未返回可用答复时，保存「旧摘要 + 生成失败说明」（`summaries.ok = 0`、
  `error` 记录原因），仍然推进指针截断旧原文，Trace 记 `history_compacted(ok=false)`；会话继续可用。
- **硬上限兜底**：每次调模型前再以 `CONTEXT_MAX_CHARS` 检查完整消息（含当前 Run 的工具结果）。仍然超出时
  从最旧的工具结果开始截断（合法 JSON 预览），然后是普通文本，最后才是 system；不删除、不重排消息，
  assistant 工具调用与结果始终成对。`context_trimmed` 事件记录裁剪量。
- **预算单位是字符数，不是精确 token**：中文约 1 字符 ≈ 1 token、英文更省，所以这是简单且偏保守的近似。
  没有引入 tiktoken 等额外依赖。

## 工具与 Session

| 工具 | 说明 |
|---|---|
| `calculator` | AST 求值，只允许数字、括号、`+ - * / // %` 与一元正负；拒绝注入、幂运算、非有限结果；表达式最长 200 字符 |
| `search` | **mock**：在固定本地语料中按关键词检索，返回 `source: "mock"` 与“不是联网/实时信息”的说明；不访问网络 |
| `weather` | **mock**：内置北京/上海/广州/深圳/杭州/成都的固定数据（支持拼音），返回 `source: "mock"` 与说明；未知城市返回工具错误；不使用随机数/当前时间 |
| `todo` | `action` ∈ add/list/update/complete/reopen/delete；标题、可选的 `due`、真实 SQLite 持久化 |

**待办作用域（硬规则）**：`todo` 的工具参数 Schema 里**没有** `session_id`，且 `additionalProperties: false`。
Runtime 通过 `ToolContext.session_id` 自动绑定当前会话，工具只用它查询/修改；模型传入 `session_id` 会被 Schema 拒绝。
所以窗口 1 的待办不会出现在窗口 2；对别的会话里的 `todo_id` 只会得到「当前会话中不存在」。

**Session 与并发**：同一个 Session 的并发提交在进程内用 `threading.Lock` 排队（`SessionService._lock_for`），
不会让两条 Run 的消息交错；不同 Session 各有各的锁。Run 的 Run 记录、消息、终止原因和 Trace
在结束时用一次 SQLite 事务原子写入，只有 `status = 'finished'` 的 Run 才会进入历史。重启程序（重新
`build_service`）后历史、待办、摘要和 Trace 都可恢复，可继续追问。真正的多进程部署需要把会话锁换成
数据库级锁，这是当前实现明确的范围边界。

## Trace

Trace 按 Run 记录，只用于排查，**永远不进模型上下文**。存在 `runs.trace_json`，CLI 用 `/trace [RunID]` 查看。
字段示例见 `demo.py` 输出。事件包括：

| 事件 | 内容 |
|---|---|
| `run_started` | 收到的输入、run/session id |
| `context_built` | 上下文消息数、按顺序的 role 列表、字符数/预算、是否压缩/裁剪、摘要字符数、包含的历史 Run 与消息数 |
| `history_compacted` | 摘要覆盖的轮次数/run id/指针、是否成功、耗时、原因（失败时 error） |
| `model_request` | 第几步、是否收尾、消息数/字符数、开放的工具名 |
| `model_retry` | 第几次重试、错误类型、等待时间 |
| `model_action` | 动作类型、工具名、文本/决策/推理的短预览（不存大段推理） |
| `model_output_invalid` | 无法解析的模型输出与反馈说明 |
| `tool_validation` | 工具名、call id、Schema 校验是否通过及错误 |
| `tool_result` | 成功与否、耗时（ms）、结果摘要、输出字符数、是否截断、错误类型 |
| `context_trimmed` | 预算裁剪原因、裁剪前后字符数、被裁剪消息数 |
| `model_call_failed` | 最终失败的模型调用：错误类型、是否可重试 |
| `closing_tool_calls_rejected` / `tool_call_ids_normalized` | 收尾仍要调工具被拒 / 工具 ID 被重新编号 |
| `run_finished` / `run_failed` | 终止原因、用掉的工具轮次、答复字数 / 未预期异常 |

Trace 不包含 API Key 或认证头；错误信息只保留状态码/类型，不打印请求头。日志与示例中只有测试用假 Key。

## CLI

```text
python -m chatagent [--env-file .env] [--session default] [--trace]

/help                查看帮助
/new [标题]          新建会话并切换
/sessions            列出所有会话
/switch <会话ID>     切换已有会话（ID 可只写前缀）
/history [条数]      查看当前会话最近历史（默认 20 条）
/runs                查看当前会话最近 Run
/trace [RunID]       查看 Trace（不填看最近一次）
/todos               查看当前会话的待办（会话隔离）
/exit 或 /quit       退出
```

普通输入直接发给当前会话的 Agent。CLI 只负责输入输出，不承载 Agent 逻辑。
`demo_real.py` 是一个一次性真实模型演示；日常使用请用 CLI。

## 网页界面（可选，不引额外依赖）

```powershell
python -m chatagent.web [--host 127.0.0.1] [--port 8000] [--env-file .env]
```

打开 `http://127.0.0.1:8000`：左侧是会话列表（可新建/切换），中间是聊天与工具调用，
右侧是当前会话的待办、最近 Run 和结构化 Trace。会话 ID 写在地址栏的 `#session=...` 里，
所以**新开一个浏览器窗口并选另一个会话**就是两个互不影响的窗口。页面由标准库
`http.server` 提供，`app.js` / `style.css` 是本仓库的静态文件；默认只监听本机、没有登录鉴权，
请不要直接暴露到公网。界面只是最薄的一层，所有 Agent 逻辑仍通过 `SessionService` 完成。

## 测试

```powershell
python -m pytest
```

默认测试全部离线、确定、不需要 API Key：假模型按剧本返回动作，覆盖以下验收组：

| 测试文件 | 覆盖 |
|---|---|
| `test_runtime.py` | 直接答复、单/多工具、同响应多调用算一轮、未知工具、坏参数、工具异常、格式错误反馈并消耗轮次、步数上限与收尾、重试与不重试、超时、输出截断、工具 ID 归一化 |
| `test_tools.py` | calculator 正确/非法/注入、search / weather mock 确定性与 mock 标注、todo 全生命周期与跨会话隔离、Schema 隐藏 `session_id`、注册表、重启持久化 |
| `test_sessions.py` | 窗口 1/窗口 2 历史与待办互不串线、重启恢复、纯对话追问、带工具追问、同会话并发串行、新会话、内部错误记录、Trace 无 Key |
| `test_context.py` | 旧事实进摘要后仍可回答、最近原文保留、不重复总结旧原文（指针推进）、不拆工具调用/结果、摘要失败降级、预算内 |
| `test_budget.py` | 字符估算、工具结果截断仍为合法 JSON、裁剪不破坏调用/结果配对、模型看到的副本 vs 原始落库消息 |
| `test_config.py` | python-dotenv 读取、环境变量覆盖、默认值、非法配置报环境变量名、`.env.example` 与默认值一致 |
| `test_deepseek.py`、`test_deepseek_http.py` | 请求/响应转换、工具定义、推理字段、异常翻译（401/403/429/5xx/超时/连接）、走真实 openai SDK 的本地 HTTP 工具往返 |
| `test_web.py` | 网页界面的 JSON API 全流程：页面/静态资源、建会话、发消息、会话详情、Trace、错误请求与 404 |
| `test_real_model.py` | **可选**：真实模型自主调用 calculator；search mock 的真实端到端；weather mock + todo 的真实端到端，默认跳过 |

当前实测（Python 3.12）：

- 默认离线：**109 passed, 3 skipped**（3 个 skip 是默认关闭的真实模型测试）；
- 在本地 `.env` 开启 `CHATAGENT_RUN_REAL_MODEL=1` 后运行全量：**112 passed**（不跳过真实模型测试）。

说明：部分受限 Windows 环境不允许 pytest 往系统临时目录写文件，本仓库测试使用 `tests/conftest.py`
里的 `project_tmp_path` fixture，把临时文件放在仓库的 `.pytest-work/`（已忽略）。

### 可选真实模型测试

在本地 `.env` 中额外设置 `CHATAGENT_RUN_REAL_MODEL=1`（且填好 `DEEPSEEK_API_KEY`），然后：

```powershell
python -m pytest tests/test_real_model.py
```

会发起真实 API 调用并产生费用，默认关闭。它验证的是模型确实根据工具描述和 Schema 自主决策，
而不是代码里写死关键词路由；默认离线测试只证明状态机正确。

## 设计取舍与边界

- **安全**：calculator 用 `ast` 白名单节点，不 `eval`；API Key 只在 `Settings` → `DeepSeekModel.from_settings`，
  不进入 Trace、日志、模型上下文、README 或测试。
- **重试只在一处**：OpenAI SDK 自带重试关闭（`max_retries=0`），Runtime 统一控制重试次数与退避，
  避免双重放大。摘要模型调用是单次尝试，失败直接走降级。
- **摘要与上下文**：基础版、字符预算近似 token；更精确的分词、向量记忆不在第一版范围内。
- **持久化**：单 SQLite 文件 + 进程内会话锁；未使用异步/多进程分布式锁。
- **外部信息工具都是 mock**：search 只查固定语料，weather 只返回固定测试数据，回答时必须说明不是真实联网搜索/真实天气。
