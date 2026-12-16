"""MCP Server（stdio 传输）：把商品域两个只读工具用协议暴露出去。

用户域工具（query_my_orders / query_my_after_sales）不在 MCP 暴露：MCP 进程没有
票据上下文，拿不到可信 userId，暴露出去要么串用户要么只能编造身份。所以工具定义
拆成两组，MCP 只用 TOOL_SPECS_PUBLIC。

**转发而不是重实现**：tools/call 一律转给 `CatalogToolbox.invoke`，参数校验、错误收敛、
结果截断全部沿用工具层那一份实现。MCP 在这里只是一层"传输"，不是第二套业务语义——
一旦照抄一遍业务逻辑，两边就会在"参数写错时谁先报错"上开始分叉。

**stdio 传输的形状**：客户端拉起本进程，一行一个 JSON-RPC 2.0 消息走 stdin，
响应一行一个写回 stdout。所以：

- **日志绝不能进 stdout**（默认就到 stderr，这里再用 `stream=sys.stderr` 钉死），
  否则一行 WARNING 就会把协议流打断，客户端表现为"收到无法解析的帧"；
- 读 stdin 用的是阻塞迭代。这是有意的：stdio 传输天然是单客户端、一问一答，
  没有并发可以饿死，把读操作塞进线程池只会多一层不可见的调度。

`python -m app.mcp.server` 就是这个进程的入口。
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys

from app.config import VERSION, get_settings
from app.mcp import protocol
from app.mcp.protocol import RpcError, is_valid_id, make_error, make_result
from app.mcp.schema import to_mcp_tools
from app.retrieval.catalog import CatalogClient, CatalogIndex
from app.tools.catalog_tools import TOOL_SPECS_PUBLIC, CatalogToolbox

log = logging.getLogger(__name__)

PROTOCOL_VERSION = "2025-06-18"
SERVER_NAME = "tradepilot"


class McpServer:
    """协议层：initialize / tools/list / tools/call 三个方法 + 错误收敛。

    没有任何 I/O 写在 handle() 里——读哪、写哪由 run_stdio() 决定。
    这样测试可以直接 await handle(...) 断言响应 dict，不必起子进程，
    而"能不能从 stdin 读到、往 stdout 写出去"另有子进程测试单独验。
    """

    def __init__(
        self,
        toolbox,
        *,
        specs: list[dict] | None = None,
        server_version: str = VERSION,
    ) -> None:
        self._toolbox = toolbox
        # 默认只暴露商品域（公开组）：用户域工具需要票据，MCP 没有可信 userId。
        # tools/list 的结果必须与 tools/call 实际接受的参数是同一份。
        self._specs = TOOL_SPECS_PUBLIC if specs is None else specs
        self._server_version = server_version

    async def handle(self, message) -> dict | None:
        """处理一条已解析的消息；返回响应 dict，通知类消息返回 None。"""
        if not isinstance(message, dict):
            return make_error(None, protocol.INVALID_REQUEST, "请求必须是 JSON 对象")

        method = message.get("method")
        # 没有 id = 通知（notifications/initialized、notifications/cancelled…）。
        # 规范要求通知**不得**有响应：回一个包会被客户端当成多余帧。
        if "id" not in message:
            if isinstance(method, str):
                return None
            return make_error(None, protocol.INVALID_REQUEST, "缺少 method")

        request_id = message.get("id")
        if not is_valid_id(request_id):
            return make_error(None, protocol.INVALID_REQUEST, "id 只能是字符串、数字或 null")
        if not isinstance(method, str) or not method:
            return make_error(request_id, protocol.INVALID_REQUEST, "缺少 method")

        try:
            result = await self._dispatch(method, message.get("params"))
        except RpcError as exc:
            return make_error(request_id, exc.code, exc.message)
        except Exception as exc:  # noqa: BLE001 - 任何漏网异常都必须收成 -32603
            # 只回异常类型：堆栈与上游报文属于内部信息，进协议流就等于漏给客户端
            log.exception("MCP 处理失败 method=%s", method)
            return make_error(
                request_id, protocol.INTERNAL_ERROR, f"内部错误: {type(exc).__name__}"
            )
        return make_result(request_id, result)

    async def handle_line(self, line: str) -> dict | None:
        """处理一行原始文本：解析失败也要回 -32700，而不是让进程静默卡住。"""
        try:
            message = json.loads(line)
        except ValueError:
            return make_error(None, protocol.PARSE_ERROR, "不是合法的 JSON")
        return await self.handle(message)

    async def _dispatch(self, method: str, params) -> dict:
        if method == "initialize":
            return self._initialize()
        if method == "tools/list":
            return {"tools": to_mcp_tools(self._specs)}
        if method == "tools/call":
            return await self._call_tool(params)
        raise RpcError(protocol.METHOD_NOT_FOUND, f"未知方法: {method}")

    def _initialize(self) -> dict:
        return {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": self._server_version},
        }

    async def _call_tool(self, params) -> dict:
        if not isinstance(params, dict):
            raise RpcError(protocol.INVALID_PARAMS, "params 必须是对象")
        name = params.get("name")
        if not isinstance(name, str) or not name:
            raise RpcError(protocol.INVALID_PARAMS, "缺少工具名 name")
        # MCP 允许省略 arguments（无参工具）；省略等价于 {}，不是"非法输入"
        arguments = params.get("arguments", {})
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            raise RpcError(protocol.INVALID_PARAMS, "arguments 必须是对象")
        try:
            raw = json.dumps(arguments, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise RpcError(protocol.INVALID_PARAMS, "arguments 不是可序列化为 JSON 的值") from exc

        # 一律转发给工具层：读目录、BM25、截断、错误收敛都在那边，这里不复刻
        text, ok = await self._toolbox.invoke(name, raw)
        return _tool_result(text, ok)

    async def run_stdio(self, stream_in=None, stream_out=None) -> None:
        """从 stdin 逐行读、往 stdout 逐行写，直到输入关闭。"""
        stdin = sys.stdin if stream_in is None else stream_in
        stdout = sys.stdout if stream_out is None else stream_out
        for line in stdin:
            if not line.strip():
                # 空行不产生响应：它不是一条消息，回包等于凭空多出一帧
                continue
            response = await self.handle_line(line)
            if response is None:
                continue
            stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            # 每帧都 flush：stdio 传输下"攒一会儿再写"只会让客户端以为服务没响应
            stdout.flush()


def _tool_result(text: str, ok: bool) -> dict:
    """工具结果 → MCP tools/call 返回值。

    `isError` 只能表示"这次调用失败了"，不能表示"查无此商品"——工具层把业务上的
    空结果与真正的故障都收敛成 ok=False，这里如实转述，不额外猜语义。
    """
    result: dict = {"content": [{"type": "text", "text": text}], "isError": not ok}
    try:
        payload = json.loads(text)
    except ValueError:
        payload = None
    # 成功时多给一份结构化结果：客户端可以直接渲染，不必正则抠文本。
    # 失败时不给——错误 JSON 不是"结果"，混进 structuredContent 会被当成数据用。
    if ok and isinstance(payload, dict):
        result["structuredContent"] = payload
    return result


def build_toolbox() -> CatalogToolbox:
    """按进程配置装配工具集合（与 /chat 路径同一套组件，只是不经过 FastAPI）。"""
    settings = get_settings()
    client = CatalogClient(settings)
    index = CatalogIndex(client, ttl_seconds=settings.catalog_cache_ttl_seconds)
    return CatalogToolbox(index, client)


def main() -> int:
    # 日志只许去 stderr：stdout 是协议流，一行 WARNING 就会让客户端收到无法解析的帧。
    # 放在 main() 而不是模块顶层，是因为被测试 import 时不该顺手改掉进程的根日志配置。
    logging.basicConfig(
        level=logging.INFO, stream=sys.stderr, format="%(levelname)s %(name)s %(message)s"
    )
    server = McpServer(build_toolbox())
    try:
        asyncio.run(server.run_stdio())
    except KeyboardInterrupt:  # Ctrl-C 是客户端关闭管道的常态，不是故障
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
