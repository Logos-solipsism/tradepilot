"""MCP 的 tool 描述由现有 TOOL_SPECS **转换**而来，不另写一份。

**为什么不手写第二份 schema**：工具的参数约束（query 长度、top_k 范围、required）
是模型与工具层共享的同一份契约，手写两份必然漂移——改一处忘一处，最终表现为
"模型按 MCP 那份传参、工具按 TOOL_SPECS 那份校验"，这类错误只会在线上出现。
所以这里只做**字段改名**，不做任何语义加工：

    OpenAI function calling          MCP tools/list
    {"type":"function",              {"name": ...,
     "function": {"name",             "description": ...,
       "description",                 "inputSchema": {...}}}
       "parameters"}}

两者描述的其实都是 JSON Schema，parameters 可以原样搬过来。
"""

from __future__ import annotations

import copy


def to_mcp_tools(specs: list[dict]) -> list[dict]:
    """把 OpenAI 风格的函数描述转成 MCP 的 tools/list 条目。

    inputSchema 做深拷贝：调用方（甚至测试）拿着返回的 dict 改一个字段，
    不该反过来污染进程里唯一的那份 TOOL_SPECS。
    """
    tools: list[dict] = []
    for spec in specs:
        function = spec.get("function") or {}
        name = function.get("name")
        if not isinstance(name, str) or not name:
            # 没有名字的工具无法被 tools/call 定位，宁可不出现在清单里
            continue
        tools.append(
            {
                "name": name,
                "description": function.get("description", ""),
                "inputSchema": copy.deepcopy(function.get("parameters") or {}),
            }
        )
    return tools
