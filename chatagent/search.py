"""search 工具：在固定、可重复的本地资料中做 mock 搜索。

这里的语料是写死的，不访问网络，也不代表实时搜索结果。模型仍需要根据工具描述
和参数 Schema 自主决定是否调用它。
"""

from __future__ import annotations

import re
from typing import Any

from .errors import ToolError
from .tools import ToolContext, ToolSpec

_MAX_QUERY_LENGTH = 200


class SearchError(ToolError):
    """搜索参数或执行失败，消息可以安全反馈给模型。"""


_MOCK_DOCUMENTS: tuple[dict[str, str], ...] = (
    {
        "id": "doc-overview",
        "title": "ChatAgent 项目概览",
        "content": (
            "ChatAgent 用 Python 3.10+ 和 SQLite 实现最小可用 Agent。"
            "它不依赖 LangGraph 等 Agent 框架，核心 Runtime、循环和上下文管理都是项目自己实现的。"
        ),
    },
    {
        "id": "doc-runtime",
        "title": "Agent Runtime 主循环",
        "content": (
            "Runtime 接收用户输入后调用模型。模型返回最终答复时结束；"
            "模型返回工具调用时，Runtime 查工具注册表、校验 JSON Schema、执行工具并回填结果，"
            "再让模型决定是否继续。最大工具轮次由 Runtime 硬性限制。"
        ),
    },
    {
        "id": "doc-session",
        "title": "Session 与 Run",
        "content": (
            "Session 是可以长期继续的对话容器，Run 是其中一次用户请求。"
            "会话历史、待办和摘要保存在 SQLite；不同 Session 的历史和待办互相隔离。"
        ),
    },
    {
        "id": "doc-tools",
        "title": "内置工具",
        "content": (
            "ChatAgent 注册了四个工具：calculator 安全计算算术表达式，"
            "search 搜索固定 mock 资料，weather 返回固定 mock 天气，"
            "todo 管理按 Session 隔离并持久化的待办。"
        ),
    },
    {
        "id": "doc-context",
        "title": "上下文与摘要压缩",
        "content": (
            "上下文顺序是系统规则、历史摘要、最近若干完整轮次、当前用户输入和当前 Run 的工具结果。"
            "历史超过轮次或预算时，旧轮次连同旧摘要压成新摘要，并保存摘要指针，避免重复总结。"
        ),
    },
    {
        "id": "doc-tests",
        "title": "离线测试与真实模型测试",
        "content": (
            "pytest 默认使用可注入的剧本假模型，离线验证主循环、工具、会话隔离、"
            "上下文压缩、异常处理和网页 API。真实模型测试用环境变量显式开启，会产生 API 费用。"
        ),
    },
)

_TERM_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]+")


def _query_terms(normalized_query: str) -> list[str]:
    """英文按词、中文按二元组检索，避免必须命中完整长短语才有结果。"""
    terms: list[str] = []
    for part in _TERM_RE.findall(normalized_query):
        if re.fullmatch(r"[\u4e00-\u9fff]+", part):
            if len(part) <= 2:
                terms.append(part)
            else:
                terms.extend(part[index : index + 2] for index in range(len(part) - 1))
        else:
            terms.append(part)
    return list(dict.fromkeys(terms))


def _score(document: dict[str, str], normalized_query: str, terms: list[str]) -> int:
    haystack = f"{document['title']} {document['content']}".casefold()
    matched_terms = sum(1 for term in terms if term in haystack)
    # 长中文查询会拆成多个二元组；只偶然命中一个字词的结果视为噪音。
    if matched_terms == 0 or (len(terms) > 2 and matched_terms < 2):
        return 0
    score = sum(haystack.count(term) * max(1, len(term)) for term in terms)
    if normalized_query in haystack:
        score += 10
    return score


def search_mock(query: str, limit: int = 3) -> dict[str, Any]:
    """在固定语料中按关键词检索；相同输入始终得到相同结果。"""
    if not isinstance(query, str) or not query.strip():
        raise SearchError("query 不能为空")
    text = query.strip()
    if len(text) > _MAX_QUERY_LENGTH:
        raise SearchError(f"query 过长（最多 {_MAX_QUERY_LENGTH} 个字符）")
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 5:
        raise SearchError("limit 必须是 1 到 5 之间的整数")

    normalized = text.casefold()
    terms = _query_terms(normalized)
    matched = [
        (score, document)
        for document in _MOCK_DOCUMENTS
        if (score := _score(document, normalized, terms)) > 0
    ]
    matched.sort(key=lambda item: (-item[0], item[1]["id"]))
    results = [
        {
            "id": document["id"],
            "title": document["title"],
            "snippet": document["content"],
        }
        for _, document in matched[:limit]
    ]
    return {
        "query": text,
        "results": results,
        "count": len(results),
        "source": "mock",
        "note": "固定模拟搜索数据，不是真实联网搜索或实时资料",
    }


def _handle_search(arguments: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    del context  # search 不需要会话上下文
    return search_mock(arguments["query"], arguments.get("limit", 3))


def search_tool() -> ToolSpec:
    return ToolSpec(
        name="search",
        description=(
            "在本地固定资料中搜索关键词（mock：不是联网搜索，也不是实时信息）。"
            "适合查 ChatAgent、Agent Runtime、Session、内置工具、上下文压缩和测试等主题。"
            "请传入简短关键词或短语；回答时说明这是模拟搜索。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": _MAX_QUERY_LENGTH,
                    "description": "简短关键词或短语，例如 SQLite、上下文压缩",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 5,
                    "description": "最多返回多少条结果，默认 3",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        handler=_handle_search,
    )
