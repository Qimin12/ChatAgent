"""weather 工具：固定、可重复的 mock 数据，不是真实天气。"""

from __future__ import annotations

from typing import Any

from .errors import ToolError
from .tools import ToolContext, ToolSpec


class WeatherError(ToolError):
    """天气查询失败（例如没有该城市的 mock 数据）。"""


# 固定模拟数据。不要在这里接入随机数或当前时间，保证 mock 可重复、可测试。
_MOCK_WEATHER: dict[str, dict[str, Any]] = {
    "北京": {
        "city": "北京",
        "condition": "晴",
        "temperature_c": 4,
        "feels_like_c": 1,
        "humidity_percent": 32,
        "wind_kph": 12,
    },
    "上海": {
        "city": "上海",
        "condition": "多云",
        "temperature_c": 9,
        "feels_like_c": 7,
        "humidity_percent": 58,
        "wind_kph": 14,
    },
    "广州": {
        "city": "广州",
        "condition": "小雨",
        "temperature_c": 16,
        "feels_like_c": 15,
        "humidity_percent": 78,
        "wind_kph": 9,
    },
    "深圳": {
        "city": "深圳",
        "condition": "阴",
        "temperature_c": 17,
        "feels_like_c": 17,
        "humidity_percent": 72,
        "wind_kph": 11,
    },
    "杭州": {
        "city": "杭州",
        "condition": "晴",
        "temperature_c": 8,
        "feels_like_c": 6,
        "humidity_percent": 45,
        "wind_kph": 10,
    },
    "成都": {
        "city": "成都",
        "condition": "雾",
        "temperature_c": 7,
        "feels_like_c": 6,
        "humidity_percent": 80,
        "wind_kph": 5,
    },
}

_CITY_ALIASES = {
    "北京": "北京",
    "北京市": "北京",
    "beijing": "北京",
    "上海": "上海",
    "上海市": "上海",
    "shanghai": "上海",
    "广州": "广州",
    "广州市": "广州",
    "guangzhou": "广州",
    "深圳": "深圳",
    "深圳市": "深圳",
    "shenzhen": "深圳",
    "杭州": "杭州",
    "杭州市": "杭州",
    "hangzhou": "杭州",
    "成都": "成都",
    "成都市": "成都",
    "chengdu": "成都",
}


def get_weather(city: str) -> dict[str, Any]:
    """返回固定 mock 天气；城市不存在时抛出 WeatherError。"""
    key = city.strip().lower().replace(" ", "")
    canonical = _CITY_ALIASES.get(key)
    if canonical is None:
        supported = "、".join(_MOCK_WEATHER)
        raise WeatherError(
            f"weather 是 mock 工具，没有城市 {city!r} 的模拟数据。可用城市：{supported}。"
        )
    # 返回副本，避免调用方修改模块级常量。
    result = dict(_MOCK_WEATHER[canonical])
    result["source"] = "mock"
    result["note"] = "固定模拟数据，不是真实天气"
    return result


def _handle_weather(arguments: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    del context
    return get_weather(arguments["city"])


def weather_tool() -> ToolSpec:
    return ToolSpec(
        name="weather",
        description=(
            "查询城市的模拟天气（mock：固定测试数据，不是真实天气）。"
            "可用城市：北京、上海、广州、深圳、杭州、成都。回答时必须说明是模拟数据。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "minLength": 1,
                    "description": "城市名，支持中文名或拼音，例如 北京 / beijing",
                }
            },
            "required": ["city"],
            "additionalProperties": False,
        },
        handler=_handle_weather,
    )
