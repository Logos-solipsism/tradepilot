"""MCP Server：协议形状、schema 同源、tools/call 转发、stdio 端到端。

全离线：工具层用桩索引 / 桩上游，子进程用例只跑协议帧，不发任何网络请求。
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

from app.mcp import protocol
from app.mcp.schema import to_mcp_tools
from app.mcp.server import McpServer
from app.retrieval.catalog import ProductDetail, ProductDoc, SkuDoc
from app.tools.catalog_tools import TOOL_SPECS, TOOL_SPECS_PUBLIC, CatalogToolbox

REPO_ROOT = Path(__file__).resolve().parents[1]


class _StubIndex:
    def __init__(self, docs=None) -> None:
        self._docs = list(docs or [])

    async def docs(self):
        return list(self._docs)


class _StubClient:
    def __init__(self, detail=None) -> None:
        self.detail = detail
        self.ids: list[int] = []

    async def fetch_detail(self, product_id: int):
        self.ids.append(product_id)
        return self.detail


def _doc(doc_id: int, title: str) -> ProductDoc:
    return ProductDoc(
        id=doc_id,
        title=title,
        description="适合日常慢跑",
        origin_price=19900,
        cover_color="#333",
        sku_count=2,
        min_price=12900,
    )


def _toolbox(index=None, client=None) -> CatalogToolbox:
    return CatalogToolbox(
        index or _StubIndex([_doc(1, "轻量跑步鞋")]),
        client or _StubClient(),
    )


def _server(toolbox=None) -> McpServer:
    return McpServer(toolbox or _toolbox())


def _call(server: McpServer, message) -> dict | None:
    return asyncio.run(server.handle(message))


def _call_line(server: McpServer, line: str) -> dict | None:
    return asyncio.run(server.handle_line(line))


def test_initialize_reports_protocol_and_tools_capability():
    resp = _call(_server(), {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})

    assert resp["jsonrpc"] == "2.0"
    assert resp["id"] == 1
    assert resp["result"]["protocolVersion"]
    # 声明了 tools 能力，客户端才会来拉清单
    assert "tools" in resp["result"]["capabilities"]
    assert resp["result"]["serverInfo"]["name"] == "tradepilot"
    assert resp["result"]["serverInfo"]["version"]


def test_tools_list_is_converted_from_tool_specs_not_handwritten():
    resp = _call(_server(), {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tools = resp["result"]["tools"]

    # MCP 只暴露商品域公开组：工具名与顺序都与 TOOL_SPECS_PUBLIC 一致
    assert [t["name"] for t in tools] == [spec["function"]["name"] for spec in TOOL_SPECS_PUBLIC]

    for tool, spec in zip(tools, TOOL_SPECS_PUBLIC):
        function = spec["function"]
        assert tool["description"] == function["description"]
        # inputSchema 与 TOOL_SPECS 的参数**逐字段相同**：手写第二份就会在这里漂移
        assert tool["inputSchema"] == function["parameters"]

    # 参数约束确实被带了过来，而不是空壳 schema
    search = next(t for t in tools if t["name"] == "search_products")
    assert search["inputSchema"]["required"] == ["query"]
    assert search["inputSchema"]["properties"]["top_k"]["maximum"] == 20
    assert search["inputSchema"]["additionalProperties"] is False


def test_tools_list_hides_user_scoped_tools():
    """MCP 没有票据上下文，绝不能暴露 query_my_orders / query_my_after_sales。"""
    resp = _call(_server(), {"jsonrpc": "2.0", "id": 11, "method": "tools/list"})
    names = [t["name"] for t in resp["result"]["tools"]]
    assert names == ["search_products", "get_product_detail"]
    assert "query_my_orders" not in names
    assert "query_my_after_sales" not in names
    for tool in resp["result"]["tools"]:
        assert "user_id" not in tool["inputSchema"].get("properties", {})
        assert "userId" not in tool["inputSchema"].get("properties", {})


def test_tools_list_does_not_alias_tool_specs_objects():
    """转换结果被改一个字段，不许反过来污染进程里唯一的那份 TOOL_SPECS。"""
    tools = to_mcp_tools(TOOL_SPECS)
    tools[0]["inputSchema"]["properties"]["query"]["maxLength"] = 9999
    assert TOOL_SPECS[0]["function"]["parameters"]["properties"]["query"]["maxLength"] == 200


def test_tools_call_forwards_to_toolbox_and_returns_text_content():
    client = _StubClient(
        ProductDetail(
            id=7,
            title="轻量跑步鞋",
            description="适合日常慢跑",
            origin_price=39900,
            cover_color="#333333",
            skus=(SkuDoc(sku_id=1, sku_code="RUN-40", spec_desc="40 码", price=12900, stock=5),),
        )
    )
    resp = _call(
        _server(_toolbox(client=client)),
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "get_product_detail", "arguments": {"product_id": 7}},
        },
    )

    result = resp["result"]
    assert result["isError"] is False
    assert result["content"][0]["type"] == "text"
    payload = json.loads(result["content"][0]["text"])
    assert payload["id"] == 7 and payload["min_price"] == 12900
    # structuredContent 与文本是同一份数据，不是另算一遍
    assert result["structuredContent"] == payload
    assert client.ids == [7]


def test_tools_call_search_uses_real_tool_layer_validation():
    """业务校验仍然归工具层：MCP 不能自己放行 query 为空的调用。"""
    resp = _call(
        _server(),
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "search_products", "arguments": {"query": "  "}},
        },
    )

    result = resp["result"]
    assert result["isError"] is True
    assert "query" in result["content"][0]["text"]
    # 失败时不给 structuredContent：错误 JSON 不是"结果"
    assert "structuredContent" not in result


def test_tools_call_tolerates_missing_arguments_and_unknown_tool():
    no_args = _call(
        _server(),
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "delete_everything"}},
    )
    assert no_args["result"]["isError"] is True
    assert "未知工具" in no_args["result"]["content"][0]["text"]


def test_unknown_method_returns_method_not_found():
    resp = _call(_server(), {"jsonrpc": "2.0", "id": 6, "method": "resources/list"})

    assert resp["error"]["code"] == protocol.METHOD_NOT_FOUND == -32601
    assert "resources/list" in resp["error"]["message"]
    assert "result" not in resp


def test_bad_params_return_invalid_params():
    server = _server()
    cases = [
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call"},  # 整个 params 缺失
        {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"arguments": {}}},
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {"name": "search_products", "arguments": ["跑步鞋"]},
        },
    ]
    for message in cases:
        resp = _call(server, message)
        assert resp["error"]["code"] == protocol.INVALID_PARAMS == -32602, message


def test_broken_json_line_returns_parse_error():
    resp = _call_line(_server(), "{not json")

    assert resp["error"]["code"] == protocol.PARSE_ERROR
    assert resp["id"] is None


def test_non_object_message_returns_invalid_request():
    assert _call_line(_server(), "[1,2]")["error"]["code"] == protocol.INVALID_REQUEST
    assert _call(_server(), "hello")["error"]["code"] == protocol.INVALID_REQUEST


def test_notification_gets_no_response():
    """无 id 的消息是通知：规范要求不响应，回包会被客户端当成多余帧。"""
    assert _call(_server(), {"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    # 但无 id 又无 method 是明确的坏请求
    assert _call(_server(), {"jsonrpc": "2.0"})["error"]["code"] == protocol.INVALID_REQUEST


def test_toolbox_exception_is_folded_into_internal_error(caplog):
    class _Boom:
        async def invoke(self, name, arguments):
            raise RuntimeError("select * from products")

    resp = _call(
        McpServer(_Boom()),
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "search_products", "arguments": {"query": "跑步鞋"}},
        },
    )

    assert resp["error"]["code"] == protocol.INTERNAL_ERROR == -32603
    # 只回异常类型：堆栈与上游报文属于内部信息，不能进协议流
    assert "RuntimeError" in resp["error"]["message"]
    assert "select * from products" not in resp["error"]["message"]
    assert "select * from products" in caplog.text


def test_stdout_carries_only_json_rpc_frames():
    """端到端：真的起 `python -m app.mcp.server`，三行请求进、三行响应出。

    这一条钉的是"协议流干净"——日志一旦写进 stdout，客户端收到的就是无法解析的帧。
    """
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "nope/nope"},
    ]
    stdin = "".join(json.dumps(r) + "\n" for r in requests)

    proc = subprocess.run(
        [sys.executable, "-m", "app.mcp.server"],
        input=stdin,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        timeout=120,
    )

    assert proc.returncode == 0, proc.stderr
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert len(lines) == 3
    frames = [json.loads(line) for line in lines]
    assert [f["id"] for f in frames] == [1, 2, 3]
    assert frames[0]["result"]["serverInfo"]["name"] == "tradepilot"
    assert len(frames[1]["result"]["tools"]) == len(TOOL_SPECS_PUBLIC)
    assert frames[2]["error"]["code"] == protocol.METHOD_NOT_FOUND
