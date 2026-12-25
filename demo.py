"""离线演示：假模型 → calculator 工具 → Session 持久化 → 最终答复。

不需要网络，也不需要 API Key：python demo.py
"""

from __future__ import annotations

import sys

from chatagent import (
    FinalAnswer,
    ScriptedModel,
    Settings,
    ToolCall,
    ToolCallBatch,
    build_service,
)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    # 使用内存数据库，演示结束不留下文件；真实运行时由 .env 的 DATABASE_PATH 决定。
    settings = Settings(database_path=":memory:", model_retry_backoff_seconds=0.0)
    model = ScriptedModel(
        [
            ToolCallBatch(
                calls=(
                    ToolCall(
                        id="call_1",
                        name="calculator",
                        arguments={"expression": "(2 + 3) * 4"},
                    ),
                )
            ),
            FinalAnswer("计算结果是 20。"),
        ]
    )
    service = build_service(settings, model=model)
    try:
        session_id = service.ensure_session("demo", title="离线演示")
        result = service.send_message(session_id, "帮我算一下 (2 + 3) * 4")
        print("最终答复:", result.answer)
        print("终止原因:", result.termination_reason)
        print()
        print("Trace:")
        print(result.trace.to_json())
    finally:
        service.close()


if __name__ == "__main__":
    main()
