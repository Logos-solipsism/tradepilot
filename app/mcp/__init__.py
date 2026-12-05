"""MCP（Model Context Protocol）服务端：把现有只读工具用协议暴露出去。

只做 **stdio 传输**：一次一问一答的 JSON-RPC 2.0 帧走 stdin/stdout。
HTTP/SSE 传输要处理会话头、并发流与鉴权，是另一件事，本仓库不做（有意）。
"""
