# AI Prompt 与问题解决记录

> 说明：本文按问题整理开发与验收过程，**不是聊天逐字稿**；“核心提示”是当时所用
> 提示思路的整理版，便于复现和评审。文中不记录真实 API Key、认证头或其他凭据。

## 1. 先定规则，再写代码

**要解决的问题**：把开放式题目变成可测试的边界，避免“看起来像 Agent”但循环、
会话和上下文都说不清。

**核心提示（整理版）**

> 先不要写实现。把题目拆成验收规则：区分 Session 与 Run、最终答复与工具调用、
> 最大轮次的硬约束、待办作用域、上下文顺序、异常终止条件。每条规则都要能对应到测试。

**采纳**

- 先写 `docs/验收说明.md`，实现与测试以它为准。
- 明确三种东西：SQLite 是完整持久状态；模型只看到 ContextManager 组装的上下文；
  Trace 只用于排查，永不进入模型上下文。
- 最大轮次由 Runtime 计数，不能只写在提示词里。

**否决**

- 直接用 LangGraph / OpenHands / OpenClaw 管理主流程（不满足“从零完成”）。
- 把数据库全部历史直接拼进每次请求（上下文不可控，也没有压缩边界）。
- 保存或回放大段隐藏思维链（没有验收价值，且会污染后续决策）。

**验证**：`docs/验收说明.md`、`tests/test_runtime.py`、`tests/test_context.py`。

## 2. 自己实现循环，用原生工具调用而不是正则 ReAct

**要解决的问题**：模型负责决策，Runtime 负责约束；增加工具不能改循环。

**核心提示（整理版）**

> 为模型动作定义 `FinalAnswer` / `ToolCallBatch` 两种内部类型。Runtime 只依赖
> `ModelClient` 接口和工具注册表；把工具名、描述、JSON Schema 传给模型，接收结构化
> tool_calls，提取最终答案、工具调用和可选 reasoning。用假模型逐条测试状态机。

**采纳**

- `chatagent/types.py` 定义类型；`chatagent/deepseek.py` 是唯一接触 OpenAI SDK 的适配层；
  `chatagent/runtime.py` 手写循环、校验、回填、终止和有限重试。
- 思考/简短决策只进入 Trace 的短预览；当前 Run 的推理可按模型协议回传给支持推理的模型，
  但不写入长期历史，也不进入下一次 Run 的上下文。
- 同一模型响应内的多个工具调用合计算一轮；用满上限后只允许一次不带 tools 的收尾调用。

**否决**

- 让模型输出一段文字，再用正则解析“Action/Thought”（格式脆弱，不是原生工具调用）。
- 使用会自动执行工具的 Agent SDK（会把核心循环交给框架）。

**验证**：`test_direct_final_answer`、`test_tool_call_then_final_answer`、
`test_max_tool_rounds_*`、`test_multiple_tool_calls_in_one_batch_count_as_one_round`、
`test_deepseek*.py`，以及可选的 `test_real_model_autonomously_calls_calculator`。

## 3. 工具必须通过注册表，边界由 Runtime 注入

**要解决的问题**：工具数量和 schema 要可扩展，工具失败不能拖垮 Agent，待办不能在窗口间串线。

**核心提示（整理版）**

> 做一个 ToolRegistry：每个工具注册名称、描述、参数 JSON Schema 和执行函数。
> 先校验 Schema 再执行；把未知工具、坏参数、异常和超时都规范成结构化失败结果交还模型。
> 待办的 `session_id` 不从模型参数里来，由 Runtime 的 ToolContext 注入，Schema 里不暴露。

**采纳**

- `calculator` 用 AST 白名单求值，不使用 `eval`。
- `search` 在固定本地语料中检索，返回 `source: "mock"` 和“不是联网/实时信息”说明。
- `weather` 是固定 mock 数据；`todo` 用 SQLite 持久化，读写都带当前会话 ID。
- 工具输出过长时截成仍是合法 JSON 的预览；独立线程执行以支持超时。

**否决**

- 把 `session_id` 放进模型可见的 Schema（模型可以传错或越权）。
- 在工具异常时把堆栈原样塞给模型（可能泄露实现细节，也不稳定）。

**验证**：`tests/test_tools.py`、`test_new_tool_only_needs_registration`、
`test_unknown_tool_*`、`test_invalid_arguments_*`、`test_tool_timeout_*`、
`test_tool_output_is_limited*`。

## 4. Session 隔离、持久化与追问

**要解决的问题**：窗口 1“查天气记待办”和窗口 2“写周报记待办”必须长期独立，重启后还能继续。

**核心提示（整理版）**

> 把 Session 和一次请求的 Run 分开。消息、Run、待办、摘要都以 Session 为作用域存 SQLite。
> 同一 Session 的并发提交要串行；不同 Session 不共享消息或待办。写测试重演两个窗口交替继续，
> 覆盖重启恢复、纯对话追问和带工具追问。

**采纳**

- `SessionService` 负责会话、进程内按 Session 加锁、Run 开始和原子落盘。
- 完整消息落库（包括 assistant 工具调用与 tool 结果），最终答复之外也保留工具参数。
- 网页只用 `#session=...` 记录当前窗口的会话；CLI 用 `/switch`，两者都走同一个 SessionService。

**边界**：锁是单进程内的；多进程部署需要换数据库级锁，README 已明确写出。

**验证**：`test_history_and_todos_survive_restart`、`test_two_sessions_do_not_mix_history_or_todos`、
`test_pure_chat_follow_up_*`、`test_tool_follow_up_*`、`test_same_session_concurrent_requests_*`。

## 5. Context：召回时机、放置位置与基础压缩

**要解决的问题**：既记住持续对话，又不把全部历史无限塞给模型；压缩不能拆开工具调用与结果。

**核心提示（整理版）**

> 固定每次请求的顺序：系统规则 → 历史摘要 → 最近完整轮次 → 当前用户输入 → 当前 Run 的工具结果。
> 新请求开始时召回摘要和最近原文，工具结果产生后立即追加，历史超预算时压缩已完成的旧轮次。
> 记录摘要指针，失败时保留旧摘要并降级，原始消息不能删。

**采纳**

- 保留最近 `KEEP_RECENT_TURNS` 个完整 Run；更早的按 Run 整体交给摘要器。
- 摘要输入包含旧摘要和新的旧轮次，因此不会每轮重读、重总结全部历史。
- 预算用字符近似 token；历史压缩后仍有硬上限兜底，优先缩短旧工具结果，再缩短普通文本。
- 当前 Run 不压缩，靠输出限长和最大轮次控制；工具调用与结果始终成对。

**否决**

- 向量库/复杂 RAG（超出第一版范围，也增加不可解释性）。
- 只保留最近 N 条消息（会丢掉旧约束、旧工具 ID 和成对关系）。
- 把失败摘要直接丢弃且仍隐藏旧原文（无法向模型解释细节为何缺失）。

**验证**：`tests/test_context.py`、`tests/test_budget.py`。其中断言了摘要指针推进、
保留轮次、工具成对、原始消息仍在、摘要失败降级和每次请求不超硬上限。

## 6. 异常与 Trace：错误也是可测试的状态

**要解决的问题**：超时、限流、坏参数、坏模型输出和无限工具调用都不能让服务挂住或崩溃。

**核心提示（整理版）**

> 列出每个终止原因及对应 Trace 事件。只有可恢复的模型错误做有限次指数退避重试；
> API Key/配置错误和不可重试请求错误只调用一次。记录模型动作、参数校验、工具耗时、
> 上下文压缩和终止原因；Trace 不得包含 Key 或完整认证头。

**采纳**

- 错误分类在 `chatagent/errors.py`；重试集中在 Runtime，SDK 自带重试关闭。
- 摘要失败、内部错误、工具错误都以结构化结果落库并记录事件。
- 每个 Run 都有终止原因，Trace 保存在 `runs.trace_json`，网页/CLI 可查看。

**验证**：`test_retryable_model_errors_*`、`test_non_retryable_model_errors_*`、
`test_repeated_model_format_errors_*`、`test_internal_error_*`、
`test_empty_input_is_rejected_and_api_key_never_enters_trace`。

## 7. 测试分层与一次真实端到端检查

**核心提示（整理版）**

> 默认测试全离线，用可注入假模型覆盖状态机；真实模型只做少量可选验证，
> 必须显式打开并说明会产生 API 费用。测试检查模型确实根据 Schema 自主调用工具，
> 而不是代码里写死关键词路由。

**采纳**

- `ScriptedModel` / `LambdaModel` 负责离线确定性测试。
- `tests/test_real_model.py` 只有在本地设置 `CHATAGENT_RUN_REAL_MODEL=1` 且有 Key 时运行。
- 兼容受限 Windows 环境：临时文件放工作区 `.pytest-work/`，不依赖系统临时目录。

**最终验收时的实际核对**（2026-12-24）

1. 重跑全量测试，真实测试当时已开启并通过；记录实际 passed/skipped 数量，不沿用旧 README 数字。
2. 逐项对照题目发现：原先只有 calculator/weather/todo，题目还点名了 `search（可 mock）`；
   已补 `chatagent/search.py`、注册、默认提示、单测、可选真实模型测试。
3. 发现必交的 AI Prompt 记录缺失，补了本文。
4. 发现 `.gitignore` 把整个 `docs/` 忽略，导致验收说明和本文不会进仓库；已移除该规则并忽略 `.idea/`。
5. 扫描工作区源码与 Git 历史中的疑似真实 Key；`.env` 被忽略、示例 Key 留空。
6. 最终验收提示（整理版）：“不要相信 README，逐条核对代码、测试和 Git 实际内容；
   区分已满足、部分满足和未满足；修复缺口后重跑离线与真实模型测试，检查没有密钥进入版本库。”
7. 用户明确本次只需检查代码、不需要提交；最终 commit / push 未执行，修复与检查结果留在工作区。

## 8. 复盘

有效的做法是先固定可验收规则，再让 Runtime 负责任的边界保持窄：模型只做两类动作，
其余（参数校验、最大轮次、持久化、摘要指针、Trace 脱敏）都由可测试的代码约束。
本项目的不足是并发锁仅限单进程、摘要只是字符预算下的基础压缩、真实模型质量依赖外部服务；
这些边界已在 README 中说明，没有把它们描述成已完成的能力。
