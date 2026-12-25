"""真实模型演示：DeepSeek 原生工具调用 → calculator / weather / todo → 最终答复。

先复制 .env.example 为 .env 并填写 DEEPSEEK_API_KEY（.env 已被 git 忽略）。
运行：python demo_real.py
日常聊天请用：python -m chatagent
"""

from __future__ import annotations

import sys
from pathlib import Path

from chatagent import SettingsError, build_service, load_settings
from chatagent.errors import ModelConfigError


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    try:
        settings = load_settings(Path(__file__).with_name(".env"))
    except SettingsError as exc:
        print(f"配置错误：{exc}")
        return 1

    try:
        service = build_service(settings)
    except ModelConfigError as exc:
        print(f"模型配置错误：{exc}")
        return 1

    try:
        session_id = service.ensure_session(title="真实模型演示")
        result = service.send_message(
            session_id,
            "请依次使用工具：先用 calculator 计算 (2 + 3) * 4，再用 weather 查北京的模拟天气，"
            "再用 todo 添加一个待办「复习 Agent 验收」，最后用中文简要总结。",
        )
        print("最终答复:", result.answer)
        print("终止原因:", result.termination_reason)
        tool_events = [event for event in result.trace.events if event["event"] == "tool_result"]
        for event in tool_events:
            print(f"工具 {event['tool']}: {'成功' if event['ok'] else '失败'}")
        print()
        print("Trace:")
        print(result.trace.to_json())
        return 0
    finally:
        service.close()


if __name__ == "__main__":
    raise SystemExit(main())
