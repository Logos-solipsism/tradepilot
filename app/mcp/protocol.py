"""JSON-RPC 2.0 协议层：只实现本仓库真正用到的那一小块，错误码用规范原值。

**为什么自己写而不是装 mcp 官方 SDK**：本仓库的依赖必须能说出理由（AGENTS.md §2），
而 SDK 会带进 anyio / httpx-sse / pydantic-settings 一串包；这里真正需要的只是
"stdin 读一行、stdout 写一行"，而协议本身是公开规范（JSON-RPC 2.0 / MCP）。
自己写还有一条实际好处：错误码与响应形状是**可读的**，出问题时不用翻 SDK 源码
猜它包了几层。

**为什么错误码写成常量并原样使用**：-32601 / -32602 / -32603 是规范值，
调用方（MCP 客户端）按它决定"该重试、该改参数、还是该报障"。
自己发明一套码等于让客户端无法理解，等于没有协议。
"""

from __future__ import annotations

from typing import Any

JSONRPC_VERSION = "2.0"

# 规范定义的错误码（JSON-RPC 2.0 §5.1 / MCP 错误约定），数值不许改
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


class RpcError(Exception):
    """在 handler 内部抛它来指定错误码。

    用异常而不是"返回 (result, error)"元组：handler 的正常路径与失败路径
    结构完全不同，混进同一种返回值形状会让每条分支都要判一次。
    """

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def is_valid_id(value: Any) -> bool:
    """JSON-RPC 的 id 只能是 string / number / null；bool 是 int 的子类，必须挡掉。"""
    if value is None or isinstance(value, str):
        return True
    return isinstance(value, int) and not isinstance(value, bool)


def make_result(request_id: Any, result: Any) -> dict:
    return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "result": result}


def make_error(request_id: Any, code: int, message: str) -> dict:
    return {
        "jsonrpc": JSONRPC_VERSION,
        "id": request_id,
        "error": {"code": code, "message": message},
    }
