from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from typing import Any

from .tools import ToolRegistry
from .trace import Trace
from .types import FinalAnswer, Message, ModelClient, ToolCall, ToolCallBatch

STEP_EXHAUSTED_MESSAGE = "本轮执行步数已用完"
DEFAULT_SYSTEM_PROMPT = (
    "你是一个简洁、可靠的助手。需要算术计算时使用 calculator 工具；"
    "看到工具结果后，再给出最终答复。"
)


@dataclass
class RunResult:
    run_id: str
    answer: str
    termination_reason: str
    trace: Trace
    messages: list[Message]


class AgentRuntime:
    """自己实现的最小 Agent 主循环：调用模型 → 校验并执行工具 → 回填结果 → 终止。"""

    def __init__(
        self,
        model: ModelClient,
        registry: ToolRegistry,
        *,
        max_tool_rounds: int = 6,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        if max_tool_rounds < 1:
            raise ValueError("max_tool_rounds 必须 >= 1")
        self.model = model
        self.registry = registry
        self.max_tool_rounds = max_tool_rounds
        self.system_prompt = system_prompt

    def run(self, user_input: str) -> RunResult:
        run_id = uuid.uuid4().hex
        trace = Trace()
        trace.record("run_started", run_id=run_id, user_input=user_input)

        messages: list[Message] = [
            Message(role="system", content=self.system_prompt),
            Message(role="user", content=user_input),
        ]

        rounds_used = 0
        while True:
            step_no = rounds_used + 1
            closing = rounds_used >= self.max_tool_rounds
            tool_definitions = [] if closing else self.registry.definitions()
            trace.record(
                "model_request",
                step=step_no,
                closing=closing,
                message_count=len(messages),
                tool_names=[item["name"] for item in tool_definitions],
            )

            action = self.model.complete(messages, tool_definitions)
            trace.record(
                "model_action",
                step=step_no,
                action="final_answer" if isinstance(action, FinalAnswer) else "tool_call",
            )

            if isinstance(action, FinalAnswer):
                messages.append(Message(role="assistant", content=action.text))
                reason = "max_steps_final_answer" if closing else "final_answer"
                trace.record("run_finished", termination_reason=reason, tool_rounds_used=rounds_used)
                return RunResult(
                    run_id=run_id,
                    answer=action.text,
                    termination_reason=reason,
                    trace=trace,
                    messages=messages,
                )

            if not isinstance(action, ToolCallBatch):
                raise TypeError(f"未知的模型动作: {type(action).__name__}")

            if closing:
                # 收尾调用只允许给最终答复；它仍要调工具，就不再执行，直接停止。
                trace.record(
                    "run_finished",
                    termination_reason="max_steps_exhausted",
                    tool_rounds_used=rounds_used,
                )
                return RunResult(
                    run_id=run_id,
                    answer=STEP_EXHAUSTED_MESSAGE,
                    termination_reason="max_steps_exhausted",
                    trace=trace,
                    messages=messages,
                )

            # 把 assistant 的工具调用和每个工具结果依次追加进当前上下文。
            messages.append(Message(role="assistant", tool_calls=action.calls))
            for call in action.calls:
                payload = self._execute_tool(call, step_no, trace)
                messages.append(
                    Message(
                        role="tool",
                        content=json.dumps(payload, ensure_ascii=False),
                        tool_call_id=call.id,
                        name=call.name,
                    )
                )

            rounds_used += 1

    def _execute_tool(self, call: ToolCall, step: int, trace: Trace) -> dict[str, Any]:
        """校验并执行一次工具调用，永远返回可交给模型的结构化结果。"""
        spec = self.registry.get(call.name)
        if spec is None:
            error = f"未知工具: {call.name}"
            trace.record(
                "tool_validation", step=step, tool=call.name, call_id=call.id, ok=False, error=error
            )
            return {"ok": False, "error": error}

        validation_error = self.registry.validate_arguments(spec, call.arguments)
        if validation_error is not None:
            trace.record(
                "tool_validation",
                step=step,
                tool=call.name,
                call_id=call.id,
                ok=False,
                error=validation_error,
            )
            return {"ok": False, "error": validation_error}

        trace.record("tool_validation", step=step, tool=call.name, call_id=call.id, ok=True)

        started = time.perf_counter()
        try:
            value = spec.handler(call.arguments)
        except Exception as exc:  # 工具异常不能打断 Run，转成失败结果交还模型
            duration_ms = (time.perf_counter() - started) * 1000
            error = f"工具执行失败: {exc}"
            trace.record(
                "tool_result",
                step=step,
                tool=call.name,
                call_id=call.id,
                ok=False,
                duration_ms=round(duration_ms, 3),
                summary=error,
            )
            return {"ok": False, "error": error}

        duration_ms = (time.perf_counter() - started) * 1000
        payload = {"ok": True, "result": value}
        trace.record(
            "tool_result",
            step=step,
            tool=call.name,
            call_id=call.id,
            ok=True,
            duration_ms=round(duration_ms, 3),
            summary=_summarize(payload),
        )
        return payload


def _summarize(payload: dict[str, Any], limit: int = 200) -> str:
    text = json.dumps(payload, ensure_ascii=False)
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"