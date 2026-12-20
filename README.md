<h1 align="center">
  <span style="color:#2563eb;">Trade</span><span style="color:#38bdf8;">Pilot</span>
</h1>

<p align="center">
  🧭 电商 AI 导购与检索服务
</p>

<p align="center">
  <strong>电商 AI 导购服务</strong> · 有界工具循环 · 三路 RRF 检索 · SSE 流式回答 · 引用溯源
</p>

<p align="center">

![CI](https://github.com/Logos-solipsism/tradepilot/actions/workflows/ci.yml/badge.svg) ![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-0.162-009688?style=for-the-badge&logo=fastapi&logoColor=white) ![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-1C3C3C?style=for-the-badge) ![faiss](https://img.shields.io/badge/faiss-IndexFlatIP-00A1E0?style=for-the-badge) ![bge-m3](https://img.shields.io/badge/bge--m3-1024d-FF6F61?style=for-the-badge) ![pytest](https://img.shields.io/badge/pytest-496%20passed-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white) ![License](https://img.shields.io/badge/license-MIT-green?style=for-the-badge)

</p>

<p align="center">
  <a href="#-功能亮点">功能亮点</a> ·
  <a href="#-截图">截图</a> ·
  <a href="#-功能总览">功能总览</a> ·
  <a href="#-技术栈">技术栈</a> ·
  <a href="#-架构概览">架构概览</a> ·
  <a href="#-快速开始">快速开始</a> ·
  <a href="#-环境变量">环境变量</a> ·
  <a href="#-项目结构">项目结构</a> ·
  <a href="#-内置脚本工具">内置脚本工具</a> ·
  <a href="#-数据模型">数据模型</a> ·
  <a href="#-部署与-ci">部署与 CI</a> ·
  <a href="#-实现机制与取舍">实现机制与取舍</a> ·
  <a href="#-接口清单">接口清单</a> ·
  <a href="#-已知边界如实">已知边界</a> ·
  <a href="#-常见问题">常见问题</a> ·
  <a href="#-路线图">路线图</a> ·
  <a href="#-致谢">致谢</a> ·
  <a href="#-license">License</a>
</p>

---

FastAPI 承载带工具循环的导购对话、SSE 流式回答与三路 RRF 商品检索，Java 后端只做鉴权、签票、转发与降级。

链路：浏览器 → Java 后端 (Spring Boot, :18090) → **本服务 (FastAPI, :8010)** → 大模型。
Java 不直接调大模型，所有 LLM 调用都发生在这里。`/chat` 与 `/search` 的调用方永远是 Java，不是浏览器；两个接口都必须带 Java 签发的内部票据。
Java 侧仓库：[Logos-solipsism/trademall](https://github.com/Logos-solipsism/trademall)（本服务只被它调用，不直接面向浏览器）。

## ✨ 功能亮点

| 亮点 | 说明 |
| --- | --- |
| 有界工具循环 | `app/agent/loop.py` 用 LangGraph `StateGraph` 编排 plan / act / finalize；最多 3 轮工具，一次 `/chat` 最多 1+3=4 次模型调用，用满轮次后 `finalize` 即使又给 `tool_calls` 也忽略。 |
| 三路 RRF 检索 | `app/retrieval/bm25.py::BM25Index.search_fused_three` 把原文 BM25、泛化词 BM25 与向量余弦按名次同权融合（RRF k=60，深度 10）；向量索引是 `app/retrieval/vector.py` 的 faiss `IndexFlatIP`。 |
| SSE 流式回答 | `app/api/routers/chat.py::_sse_stream` 在 `stream=true` 时吐 `delta` / `done` / `error` 帧；每一轮模型调用都走 `stream_round`，`done` 在会话落盘之后才发，并带 `session_id`、`tool_calls`、`usage`、`sources`。 |
| 引用溯源 | `app/agent/sources.py::extract_sources(traces)` 从工具实际返回的 `ToolTrace.result` 提取商品引用，签名里没有 answer 参数，模型编的 id 不会被当成引用。 |
| 用户域只读工具 | `app/tools/order_tools.py::UserScopedToolbox` 每次请求把票据里的 `user_id` 绑定到工具调用，只能查本人订单 / 售后；四个工具全部只读（见「功能总览 · 四个只读工具」）。 |
| 上下文压缩 | `app/session/compaction.py` 在「尚未被摘要覆盖的消息数」超过 12 条时触发，只压游标之后、保留区之前的消息并与旧摘要合并，摘要与覆盖游标随会话持久化；保留最近 6 条，fake 模式跳过，失败保留旧摘要且不推进游标。 |
| MCP Server | `app/mcp/server.py` 仅 stdio，用 JSON-RPC 2.0 暴露公开商品域两个只读工具；schema 由 `TOOL_SPECS_PUBLIC` 转换，不另写一份。 |
| 分段观测 | `app/observability/timing.py::StageRecorder` 用单调时钟记录各段耗时，`instrument.py::CountedLlm` / `CountedToolbox` 给 LLM 与工具调用计时；请求收尾只打一行 JSON，零 IO、零锁。 |

## 📸 截图

> 本地真实运行 `uvicorn app.main:app --host 127.0.0.1 --port 8010` 后截的 `/docs` 页面（1440×900 @2x）。接口定义由代码里的 Pydantic 模型生成，不是手写文档。

**Swagger 总览** — `/docs` 的 OpenAPI 总览：`/health`、`/search`、`/chat` 三组接口，全部要 `X-Internal-Ticket`（`/health` 除外）

<p align="center"><img src="docs/screenshots/tradepilot-01-swagger.png" width="900"></p>

**`POST /chat` 请求体契约** — 展开后的 schema：`message` / `session_id` / `trace_id` / `stream`，`stream=true` 时返回 SSE

<p align="center"><img src="docs/screenshots/tradepilot-02-swagger-chat.png" width="900"></p>

## 🧩 功能总览

按模块说明已实现能力，每一条都对应仓库里的真实代码；取舍与局限见「⚠️ 已知边界（如实）」与「⚙️ 实现机制与取舍 · 刻意不做」。

### 导购对话与工具循环

`/chat` 走 `app/agent/loop.py`：`system` 提示词 + 历史 + 本轮问题 → 模型。模型要求调工具时，执行后把结果以 `role=tool` 回灌，最多 **3 轮**（一次 `/chat` 上界 1+3=4 次模型调用，成本可算）；用满轮次仍未收敛时，再发一次只收文字的收口请求，即使又给 `tool_calls` 也忽略——否则「上限」形同虚设。编排用 LangGraph `StateGraph`（plan / act / finalize 三节点），`recursion_limit` 按最坏路径换算（最坏 `2 * max_rounds + 1` 个超步），单次 `/chat` 的模型调用次数有确定上界 `1 + max_rounds`。流式每一轮只调一次 `stream_round`、有界重试、工具失败收敛与 fake 模式等细节，见「⚙️ 实现机制与取舍 · 有界工具循环与流式」。

#### 四个只读工具

四个工具定义集中在 `app/tools/specs.py`（`/chat` 给模型看 `TOOL_SPECS = TOOL_SPECS_PUBLIC + TOOL_SPECS_USER`），全部只读：

| 工具 | 域 | 参数 | 打到的上游 | 只读 |
| --- | --- | --- | --- | --- |
| `search_products` | 公开-商品域（MCP 也暴露） | `query`（1~200 字，必填）、`top_k`（1~20，默认 8，上限 20） | 工具层调用本服务 `BM25Index.search_fused`（两路 BM25 融合），不是线上 `/search` 的三路 | 是 |
| `get_product_detail` | 公开-商品域（MCP 也暴露） | `product_id`（正整数，必填，须来自搜索结果） | Java `GET /api/agent/products/{id}` | 是 |
| `query_my_orders` | 用户域仅 /chat | `order_no`（可选，非空字符串，精确匹配；不传列出本人最近若干单） | Java 只读 `/api/agent/trade-orders`（带 `X-Agent-Token`） | 是 |
| `query_my_after_sales` | 用户域仅 /chat | `order_no`（可选）、`status`（可选：`APPLIED` / `APPROVED` / `REJECTED` / `REFUNDED`） | Java 只读 `/api/agent/after-sales`（带 `X-Agent-Token`） | 是 |

- 用户域工具（`query_my_orders`、`query_my_after_sales`）**不在 MCP 暴露**：MCP 进程没有票据上下文，拿不到可信 `userId`，暴露出去要么串用户要么只能编造身份；所以 MCP 只用 `TOOL_SPECS_PUBLIC`。它们只在 `/chat` 生效，由每次请求新建的 `UserScopedToolbox`（`app/tools/order_tools.py`）绑定票据里的 `user_id`（共享底座 `CatalogToolbox` 不存用户态）；模型参数里出现 `user_id` 等未知字段会被严格字段白名单拒绝。
- 用户域工具上游字段对齐 Java 的 Agent VO；只能查本人记录，不能支付、取消或修改。
- `search_products` 在工具层调用 `BM25Index.search_fused`（两路 BM25 融合），不是线上 `/search` 的三路；结果回灌给模型的单条文本上限 2000 字，超出追加 `...(已截断)`。
- 工具失败（上游超时 / 非 2xx / 结构不符 / 参数非法）一律收敛成中文 error JSON、`ok=false`，不向上抛异常；模型拿到可归类摘要（如「商品服务暂时不可用」），不是 traceback。原因只进日志，不进返回给模型的文本。

**引用溯源（sources）**：答案下方列出本次引用到的商品，可点击跳详情。**从工具实际返回里提取，而不是让模型标注**——模型标的 id 可能是编的，`extract_sources(traces)` 的签名里没有 answer 参数，物理上拿不到模型输出；因此 sources 与生成侧护栏读的是同一份 `ToolTrace.result`。实现只读 `ok=True` 的商品域工具 trace，按 `product_id` 出现顺序去重；被截断或非法的 JSON、错误报文直接跳过，不给错引用。同步 `data.sources` 与流式 `done.sources` 用同一个提取函数（`app/agent/sources.py`）。

### 检索与 RRF

`POST /search` 走 `app/retrieval/bm25.py::BM25Index.search_fused_three` 的三路 RRF 融合：原文 token 的 BM25、泛化词（同义词 / 上下位 / 错别字纠正）BM25、向量余弦召回。三路同权按名次融合（RRF k=60，深度 10）；`hits[].score` 是融合分（量级 `0.03），不是相关度百分比、不可跨版本比较；`top_k` 只截断长度、不参与排序，融合池不足时按第一路完整 BM25 排序补位。三路定义、向量召回与全部实测数字见「⚙️ 实现机制与取舍 · 检索与评估」。

### 向量召回

第三路是 faiss `IndexFlatIP`（`app/retrieval/vector.py`，L2 归一化后内积即余弦）。Embedder 在 `app/retrieval/embedding.py`：有 `EMBEDDING_API_KEY` 走 OpenAI 兼容的 `/embeddings`（默认 `BAAI/bge-m3`，1024 维），没有则走确定性 blake2b 有符号哈希向量降级（`is_fake=True`）。两层缓存（文档向量 + query 向量有界 LRU 256 条 / TTL 300 秒）在 `app/retrieval/vector_cache.py`；首次 `/search` 后台线程懒建索引、本次请求先走两路；embedding 失败降级两路并打 WARNING。机制、降级策略与取舍见「⚙️ 实现机制与取舍 · 第三路：向量召回」。

### 会话与上下文压缩

会话后端 `SESSION_BACKEND=memory|redis`（`app/session/`）：只落 `user` + `assistant` 两条，工具往返不进历史；存 `memory` 时进程重启即失忆、多 worker 互相看不见，`redis` 连不上会明确告警并降级内存（`app/session/factory.py`）。窗口 `SESSION_WINDOW=20`、TTL `SESSION_TTL_DAYS=7`。

上下文压缩（compaction，`app/session/compaction.py`）：尚未被摘要覆盖的消息超过阈值时，只把游标之后、保留区之前的新增消息交给 LLM，与旧摘要合并成一份新摘要，以 system 文本注入。默认 `DEFAULT_THRESHOLD=12` / `DEFAULT_KEEP_RECENT=6`，`threshold <= 0` 关闭；压缩跳过 fake 模式（没有 key 时不伪造摘要）。摘要与覆盖游标（`CompactionState(summary, covered)`）随会话存进同一个 store（`<session_key>:compaction`，memory / redis 各自实现，TTL 与会话一致），不写进会话历史列表；失败 / 空摘要 / fake 模式保留旧摘要、不推进游标（详见「⚠️ 已知边界（如实）」）。

### 安全票据

内部票据校验（Java → Python 的唯一信任凭据，fail-closed，`app/security/ticket.py`）：`/chat` 与 `/search` 都必须带 Java 签发的 `X-Internal-Ticket`；`INTERNAL_SECRET` 为空时全部 401。请求体 `extra="forbid"`，没有也不允许 `user_id`，用户身份只能来自票据。票据格式见「⚙️ 实现机制与取舍 · 内部票据格式」。

反向调用 Java `/api/agent/**` 不经过内部票据，改用 `X-Agent-Token`（`AGENT_SERVICE_TOKEN`）；token 为空时 fail-closed，目录拉取直接报错（`/search` 真实 HTTP 502，不返回空列表），工具失败收敛为 `ok=false` 并继续对话。

### MCP

- MCP Server（**仅 stdio**）：`python -m app.mcp.server` 把公开商品域两个只读工具用 JSON-RPC 2.0 暴露给 MCP 客户端；schema 由 `TOOL_SPECS` 转换而来，不另写一份（当前 MCP 默认只取公开组 `TOOL_SPECS_PUBLIC`）。
- `app/mcp/server.py` 处理 `initialize` / `tools/list` / `tools/call`，协议版本 `2025-06-18`；`tools/call` 一律转发 `CatalogToolbox.invoke`，不重实现业务语义。日志只进 stderr，stdout 只走协议帧。用户域 `query_my_orders` / `query_my_after_sales` 不暴露：MCP 没有票据上下文，拿不到可信 `userId`（理由见上「四个只读工具」）。

### 可观测与评估

观测在 `app/observability/`：
- `timing.py`：`StageRecorder` 用 `perf_counter()` 单调时钟记录分段耗时，`stage()` 只做一次差分 + 往 list append 小 dict，零 IO、零锁；整行 JSON 只在请求收尾打一次（`trace_id` / `route` / `total_ms` / `stages` 固定，其余随路由给上下文）。
- `instrument.py`：`CountedLlm` / `CountedToolbox` 以包装器方式给 LLM 与工具调用计时，不改被包对象；多轮调用用同名自增编号区分（流式每轮同样计时，阶段名仍记 `llm.complete_stream`）。
- `/chat`（同步与流式）与 `/search` 都在收尾 `timing.emit(...)` 打一行 JSON；`/health` 额外报告 `search` / `vector` / `vector_state` 状态。
- 不引入 OpenTelemetry：这里只需要回答「检索、工具、LLM 各占多少毫秒」，`perf_counter()` 零依赖且足够。
- `GET /health`：探活（免票据），如实报告 `llm` 真假、`sessions` 会话后端、`search` 索引是否就绪，以及 `vector` / `vector_state`（real / fake / off、idle / building / ready / degraded）。

评估集：
- 离线 IR 评估（`app/eval/run_eval.py`）：150 条固定商品（`app/eval/fixture_catalog.py`）/ 100 条 query（`app/eval/labels.py`，exact 40 / partial 30 / paraphrase 30），指标 Recall@10 / NDCG@10 / MRR@10；支持 `--mode bm25|fused|fused3`、`--split`、`--depth`。评估集自带三道护栏（paraphrase 禁止自证、禁止高字面重合、exact 反向校验），被 `tests/test_eval_labels.py` 钉住；先写期望再跑结果，不许跑完改期望。
- 生成侧评估（`app/eval/run_gen_eval.py`）：22 条用例（`app/eval/gen_cases.py`，direct 12 / empty 6 / chitchat 4），规则判定三类硬指标——id 越界率、价格越界率、工具使用率，不用 LLM-as-Judge；工具返回集合由 `ToolHarvest` 在工具层拦截收集。商品目录用 `app/eval/fixture_toolbox.py` 的 `FixtureToolbox`（用 150 条 fixture 商品建 `BM25Index`，shape 对齐 `CatalogToolbox`，不依赖 Java 服务）。真实 key 实测与局限见「⚙️ 实现机制与取舍 · 生成侧评估」与「⚠️ 已知边界（如实）」。

## 🛠 技术栈

| 层 | 选型 |
| --- | --- |
| 语言与运行时 | Python 3.12 |
| Web 框架 | FastAPI（`app/main.py`，uvicorn 启动，默认端口 8010） |
| 数据校验 | Pydantic v2（请求体 `extra="forbid"`，响应信封） |
| 编排 | LangGraph `StateGraph`（`app/agent/loop.py`，plan / act / finalize 三节点）；流式路径 `stream_final_answer` 每轮走 `stream_round` |
| 生成模型 | OpenAI 兼容 `/chat/completions`（httpx 直连，默认 `Qwen/Qwen2.5-7B-Instruct`）；无 key 时 fake 模式 |
| 检索 | 纯标准库 BM25 + 同义词 / 上下位 / 错别字泛化 + RRF（k=60，depth=10） |
| 向量召回 | faiss `IndexFlatIP`（`app/retrieval/vector.py`）+ numpy；embedding 默认 `BAAI/bge-m3`（1024 维），无 key 时 blake2b 有符号哈希降级 |
| 会话 | 进程内存或 Redis（`SESSION_BACKEND=memory / redis`） |
| MCP | 仅 stdio，JSON-RPC 2.0（`app/mcp/server.py`，协议版本 `2025-06-18`） |
| 观测 | 自研 `perf_counter()` 分段计时（`app/observability/timing.py`）+ LLM / 工具包装器 `instrument.py`，零额外依赖 |
| 测试 | pytest（`requirements-dev.txt`），全部离线（496 passed / 34 个 `test_*.py`） |
| 许可 | MIT（`LICENSE`） |

**依赖清单**：`requirements.txt` 为 `fastapi` / `uvicorn` / `pydantic` / `httpx` / `redis` / `numpy` / `faiss-cpu`；`requirements-dev.txt` 在其上追加 `pytest`。

## 🏗 架构概览

```text
浏览器
   │  只访问 Java 的 /api/**（不直连本服务）
   ▼
Java 后端（Spring Boot :18090，application.yml：SERVER_PORT 默认 18090）
   │
   ├── /api/ai/**  ── 带 X-Internal-Ticket（HMAC，含 userId）──▶  Python :8010
   │      /chat、/chat/stream、/search 由 Java 转发；Java 只做鉴权、限流、签票与降级
   │
   └── /api/agent/**  ◀── 带 X-Agent-Token ──  Python :8010 反向只读查询
          GET /products、/products/{id}、/trade-orders、/after-sales（AgentAuthInterceptor 校验）

Python 本服务（FastAPI :8010，app.main:app）──▶ 大模型（LLM_BASE_URL/chat/completions，OpenAI 兼容）
   ├── POST /chat（X-Internal-Ticket；stream=true → SSE delta / done / error）
   │      ├── 会话存储：memory 或 Redis（REDIS_URL 默认 redis://127.0.0.1:6379/0）
   │      ├── 上下文压缩：LLM 摘要注入 system prompt
   │      └── 工具循环：最多 3 轮工具（商品域 + 用户域，全部只读）
   ├── POST /search（X-Internal-Ticket）
   │      ├── 商品目录：从 Java /api/agent/products 分页拉取 + TTL 缓存
   │      └── 三路 RRF：BM25 + 泛化词 BM25 + faiss 向量（EMBEDDING_BASE_URL）
   ├── GET /health（免票据）
   └── MCP stdio：python -m app.mcp.server（公开商品域只读工具）
```

- **浏览器**：不直接访问本服务；只访问 Java 的 `/api/**`。
- **Java 后端（:18090）**：`/api/ai/**` 带 `X-Internal-Ticket` 转发到 Python；`application.yml` 中 AI 服务地址默认 `AI_SERVICE_BASE_URL=http://127.0.0.1:8010`。Java 不直接调大模型。
- **Python 本服务（:8010）**：FastAPI 三个入口 `/chat`、`/search`、`/health`（`app/api/routers/`）。所有 LLM 调用发生在 Python。
- **大模型**：OpenAI 兼容 `LLM_BASE_URL/chat/completions`，无 `LLM_API_KEY` 时 fake 模式；embedding 走独立的 `EMBEDDING_BASE_URL/embeddings`（默认复用同一 SiliconFlow 地址，但不复用 `LLM_API_KEY`）。
- **反向调用 Java（X-Agent-Token）**：商品目录、商品详情、本人订单、本人售后都只读查询 Java 的 `/api/agent/**`；`AGENT_SERVICE_TOKEN` 为空时 fail-closed。`/api/agent/**` 不走内部票据。
- **Redis**：仅在 `SESSION_BACKEND=redis` 时使用，存会话历史（默认 `REDIS_URL=redis://127.0.0.1:6379/0`）；连不上会告警并降级为内存。
- **商品目录索引**：`CatalogClient` 从 Java `/api/agent/products` 分页拉取（上游分页硬上限 100/页），`CatalogIndex` 按 `CATALOG_CACHE_TTL_SECONDS`（默认 300 秒）缓存为进程内 docs list；BM25 与向量索引都以这份 list 对象身份判换代。

## 🚀 快速开始

### 环境要求

| 项目 | 要求 | 说明 |
| --- | --- | --- |
| Python | 3.12 | 运行本服务（现有开发环境用 `.venv`） |
| pip | 可安装 `requirements-dev.txt` | `fastapi` / `uvicorn` / `pydantic` / `httpx` / `redis` / `numpy` / `faiss-cpu` / `pytest` |
| Java 后端 trademall | 可选，默认 `http://127.0.0.1:18090` | 要真实商品目录 / 订单 / 售后数据时需要；测试与 fake 路径不需要 |
| Redis | 可选 | 仅 `SESSION_BACKEND=redis` 需要；默认 memory |
| 大模型 / embedding API Key | 可选 | 不配时分别走 fake 占位与哈希向量降级；跑测试不需要 |

### 本地启动

1. 建虚拟环境并安装依赖（PowerShell）：

```
D:\Anaconda3\python.exe -m venv .venv
.venv\Scripts\python.exe -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements-dev.txt
```

2. 设置内部票据密钥（必须与 Java 侧 `trademall.ai.internal-secret` / `AGENT_INTERNAL_SECRET` 一致；为空时所有带票据接口 fail-closed 401）：

```
$env:INTERNAL_SECRET="test-secret"
```

3. 启动本服务（默认监听 :8010）：

```
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8010
```

4. （可选）需要真实商品目录 / 订单 / 售后时，同时启动 Java 后端（默认 :18090），配置 `AGENT_SERVICE_BASE_URL` 与 `AGENT_SERVICE_TOKEN`；需要 Redis 会话时设 `SESSION_BACKEND=redis` 与 `REDIS_URL`。

### 测试

```
.venv\Scripts\python.exe -m pytest -q
```

**496 passed**（34 个 `test_*.py`），全部离线：LLM 用 stub（`httpx.MockTransport` 注入 / 自定义 fake client），商品目录用假 client 注入，不发真实网络请求，不需要 MySQL / Redis / 外部数据库 / 大模型或 embedding API Key。

## 🔑 环境变量

以 `app/config.py` 的 `Settings` 字段与默认值为准（`.env` 只填尚未存在的键，真实环境变量优先；`get_settings()` 带 `lru_cache`，改完需重启）。共 21 个环境变量：

| 变量 | 是否必需 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `INTERNAL_SECRET` | 使用 `/chat`、`/search` 时必须 | 空（fail-closed，全部 401） | 与 Java 共享的 HMAC 密钥，校验 `X-Internal-Ticket` |
| `LLM_BASE_URL` | 否 | `https://api.siliconflow.cn/v1` | OpenAI 兼容生成模型地址 |
| `LLM_API_KEY` | 否 | 空 → fake 模式，仅本地开发占位 | 为空时不发网络请求，`/health` 报 `llm=fake` |
| `LLM_MODEL` | 否 | `Qwen/Qwen2.5-7B-Instruct` | 生成模型名 |
| `LLM_TIMEOUT_SECONDS` | 否 | `30` | 生成模型超时（秒），必须是有限正数，启动时校验 |
| `LLM_TEMPERATURE` | 否 | `0`（贪心解码；导购结果要能复盘） | 取值 0~2，越界在 `Settings` 构造期报错 |
| `LLM_TOP_P` | 否 | `1.0`（不截断候选集） | 取值 0~1，越界在构造期报错 |
| `LLM_MAX_ATTEMPTS` | 否 | `3` | 总尝试次数，1=不重试；可重试 = 429 / 5xx / 超时 / 连接错，其他 4xx 与解析失败不重试；指数退避 `backoff * 2**(attempt-1)` 上限 2s，`Retry-After` 整数秒也受 2s 上限；流式只在尚未吐 delta 前重试；必须 >= 1 |
| `LLM_RETRY_BACKOFF_SECONDS` | 否 | `0.2` | 指数退避基数（秒），上限 2s；必须 >= 0 |
| `SESSION_BACKEND` | 否 | `memory` | `memory` 或 `redis`；其他值构造期报错 |
| `SESSION_WINDOW` | 否 | `20` | 保留最近消息条数，必须 >= 1 |
| `SESSION_TTL_DAYS` | 否 | `7` | 会话 TTL（天），必须 >= 1 |
| `REDIS_URL` | 否 | `redis://127.0.0.1:6379/0` | `SESSION_BACKEND=redis` 时的 Redis 地址 |
| `AGENT_SERVICE_BASE_URL` | 否 | `http://127.0.0.1:18090` | Java 后端地址（反向只读查询） |
| `AGENT_SERVICE_TOKEN` | 使用 `/search`、目录 / 订单工具时必须 | 空 → fail-closed（`/search` 直接 502，不返回空列表） | 反向调 Java 的 `X-Agent-Token` |
| `CATALOG_CACHE_TTL_SECONDS` | 否 | `300` | 商品目录 TTL（秒），到期交出新 docs list 并触发索引换代 |
| `EMBEDDING_BASE_URL` | 否 | `https://api.siliconflow.cn/v1` | OpenAI 兼容 embedding 地址 |
| `EMBEDDING_API_KEY` | 否 | 空 → 确定性哈希向量降级 | 为空时不调真实 embedding，`is_fake=True` |
| `EMBEDDING_MODEL` | 否 | `BAAI/bge-m3` | embedding 模型（1024 维） |
| `EMBEDDING_DIMENSION` | 否 | `1024` | 向量维度，必须 >= 1；哈希降级也用同一维度 |
| `EMBEDDING_TIMEOUT_SECONDS` | 否 | `30` | embedding 超时（秒），必须是有限正数，启动时校验 |

## 📁 项目结构

```text
tradepilot/
├── app/
│   ├── main.py              # create_app()：装配 FastAPI、路由、异常处理器、vector_cache
│   ├── config.py            # Settings（frozen）+ load_settings() + get_settings()(lru_cache)
│   ├── errors.py            # AppError / UpstreamError / TicketInvalidError
│   ├── env_file.py          # .env 加载（只填尚未存在的键）
│   ├── agent/
│   │   ├── loop.py          # run_tool_loop（LangGraph StateGraph）/ stream_final_answer（每轮 stream_round）
│   │   ├── prompt.py        # SYSTEM_PROMPT
│   │   └── sources.py       # extract_sources(traces)：从工具返回提取引用
│   ├── api/
│   │   ├── deps.py          # require_ticket、UserScopedToolbox 装配、共享组件依赖
│   │   ├── schemas.py       # 请求体（extra="forbid"）与响应信封
│   │   └── routers/
│   │       ├── chat.py      # POST /chat（JSON 信封 + SSE 流式）
│   │       ├── search.py    # POST /search（三路 RRF + 两路降级）
│   │       └── health.py    # GET /health
│   ├── eval/
│   │   ├── fixture_catalog.py   # 150 条固定评估商品
│   │   ├── fixture_toolbox.py   # FixtureToolbox：用 150 条 fixture 商品建 BM25Index，shape 对齐 CatalogToolbox，供 run_gen_eval 离线/真 key 跑
│   │   ├── labels.py        # 100 条评估 query 及分组
│   │   ├── metrics.py       # Recall / NDCG / MRR / 字面覆盖率
│   │   ├── run_eval.py      # python -m app.eval.run_eval --mode bm25|fused|fused3
│   │   ├── gen_cases.py     # 22 条生成侧用例（direct 12 / empty 6 / chitchat 4）
│   │   ├── gen_metrics.py   # id 越界率 / 价格越界率 / 工具使用率判据
│   │   └── run_gen_eval.py  # python -m app.eval.run_gen_eval [--fake] [--limit N]（默认真实 LLM，商品目录离线）
│   ├── llm/
│   │   └── client.py        # OpenAI 兼容 /chat/completions：complete + complete_stream + stream_round（含 LlmStreamChunk），有界重试，fake 模式
│   ├── mcp/
│   │   ├── server.py        # stdio JSON-RPC 2.0：initialize / tools/list / tools/call
│   │   ├── protocol.py      # JSON-RPC 错误码与帧工具
│   │   └── schema.py        # TOOL_SPECS → MCP tool schema
│   ├── observability/
│   │   ├── timing.py        # StageRecorder：perf_counter 分段计时，收尾一行 JSON
│   │   └── instrument.py    # CountedLlm / CountedToolbox 包装器（含 stream_round 计时）
│   ├── retrieval/
│   │   ├── catalog.py       # CatalogClient（Java /api/agent/products）+ CatalogIndex（TTL）
│   │   ├── bm25.py          # BM25Index.search / search_fused / search_fused_three（RRF）
│   │   ├── tokenize.py      # 分词
│   │   ├── synonyms.py      # 同义词 / 上下位 / 错别字词表
│   │   ├── expand.py        # 查询泛化
│   │   ├── vector.py        # faiss IndexFlatIP 向量索引
│   │   ├── embedding.py     # Embedder：真实 /embeddings + 哈希降级
│   │   └── vector_cache.py  # VectorCache：文档向量 + query 向量 LRU(256, TTL 300s)
│   ├── security/
│   │   └── ticket.py        # HMAC 内部票据签发校验 + 单进程 nonce 去重
│   ├── session/
│   │   ├── base.py          # SessionStore 协议、trim_window、session_key
│   │   ├── memory.py        # MemorySessionStore
│   │   ├── redis_store.py   # RedisSessionStore
│   │   ├── factory.py       # memory|redis 工厂；Redis 连不上降级内存
│   │   └── compaction.py    # 上下文压缩：should_compact / compact_incremental / inject_summary
│   └── tools/
│       ├── specs.py         # TOOL_SPECS_PUBLIC / TOOL_SPECS_USER / 参数限制
│       ├── catalog_tools.py # CatalogToolbox：search_products / get_product_detail
│       ├── order_tools.py   # UserScopedToolbox：query_my_orders / query_my_after_sales
│       └── order_client.py  # AgentOrderClient：Java /api/agent/trade-orders、/after-sales
├── tests/                   # pytest 离线单测（33 个 test_*.py）
├── requirements.txt         # 运行依赖
├── requirements-dev.txt     # -r requirements.txt + pytest
├── pytest.ini
├── .env.example
├── AGENTS.md
└── README.md
```

## 🧰 内置脚本工具

仓库没有单独的 scripts 目录；可执行的入口都是模块或根目录配置文件：

| 工具 / 命令 | 说明 |
| --- | --- |
| `.venv\Scripts\python.exe -m pytest -q` | 唯一验收命令，全离线（不需要 MySQL / Redis / 外部数据库 / 大模型或 embedding API Key） |
| `.venv\Scripts\python.exe -m app.eval.run_eval --mode bm25\|fused\|fused3` | 离线 IR 评估（Recall@10 / NDCG@10 / MRR@10）；支持 `--split`、`--depth`；`fused3` 需要真实 embedding key |
| `.venv\Scripts\python.exe -m app.eval.run_gen_eval` | 生成侧评测（22 条用例）；默认真实 LLM（`load_settings()`）+ 离线 150 条 `FixtureToolbox`；`--fake` 走 fake 冒烟（只验证报告/退出码链路，不代表任何质量结论）；`--limit N` 只跑前 N 条；有三率失败时退出码 1 |
| `.venv\Scripts\python.exe -m app.mcp.server` | MCP stdio 服务（JSON-RPC 2.0，协议版本 `2025-06-18`） |
| `.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8010` | 启动本服务（见「🚀 快速开始 · 本地启动」） |
| `requirements.txt` / `requirements-dev.txt` | 依赖清单；后者 = 前者 + `pytest` |
| `.github/workflows/ci.yml` | CI：只跑 `python -m pytest -q`（见「🐳 部署与 CI」） |

## 🗄 数据模型

**无关系库**：本仓库没有 MySQL / 关系数据库，也没有 schema 或迁移脚本。状态全部是「会话 / 摘要存储 + 进程内索引」：

| 存储对象 | 位置 | 结构 / 键 | 生命周期 |
| --- | --- | --- | --- |
| 会话历史 | `app/session/memory.py`（`SESSION_BACKEND=memory`）或 `redis_store.py`（`redis`） | 只落 `user` + `assistant` 两条，工具往返不进历史；窗口 `SESSION_WINDOW=20` | memory：进程重启即失忆、多 worker 互相看不见；redis：TTL `SESSION_TTL_DAYS=7`；连不上会明确告警并降级内存（`factory.py`） |
| 上下文压缩摘要与覆盖游标 | 同一个 session store，另起键 `<session_key>:compaction` | `CompactionState(summary, covered)`，不写进会话历史列表 | TTL 与会话一致；memory / redis 各自实现；触发阈值 `DEFAULT_THRESHOLD=12`、保留最近 `DEFAULT_KEEP_RECENT=6` 条 |
| 商品目录 docs list | 进程内 `CatalogIndex`（`app/retrieval/catalog.py`） | 从 Java `/api/agent/products` 分页拉取（上游分页硬上限 100/页） | 按 `CATALOG_CACHE_TTL_SECONDS`（默认 300 秒）过期换新 list；BM25 与向量索引都以这份 list 对象身份判换代 |
| 向量索引（文档向量） | 进程内 `VectorCache._index`（faiss `IndexFlatIP`） | 维度 `EMBEDDING_DIMENSION=1024`，L2 归一化后内积即余弦 | 不持久化；进程重启后第一次 `/search` 重新 embed；docs list 身份变化 / 目录 TTL 到期即整份重建 |
| query 向量缓存 | 进程内 `CachedEmbedder` 有界 LRU | 256 条，TTL 300 秒；文档向量与 query 向量共用同一份 256 条 LRU | 容量淘汰（LRU）/ TTL 过期；多 worker 各有一份 |
| 内部票据 nonce 去重 | 进程内存（`app/security/ticket.py`） | 单进程实现 | 多 worker 下不构成跨进程防重放 |
| 评估语料 | `app/eval/fixture_catalog.py` / `fixture_toolbox.py` | 150 条固定 `ProductDoc` 建 `BM25Index`；100 条 query（`labels.py`）；22 条生成侧用例（`gen_cases.py`） | 固定 fixture，不依赖 Java 服务、不发网络请求 |
| 会话压缩阈值约束 | `app/session/compaction.py` | 阈值必须严格小于 `SESSION_WINDOW` | 否则存储层先把历史裁到窗口以内、压缩一次都不会触发 |

## 🐳 部署与 CI

**CI**（`.github/workflows/ci.yml`）：push 到 `main` 与 pull_request 触发，`ubuntu-latest` + Python 3.12，三步：安装 `requirements-dev.txt` → `python -m pytest -q`。CI 里不需要 MySQL / Redis / 大模型 key：测试全部离线，LLM 调用用 `httpx.MockTransport` 注入假响应，商品目录用假 client 注入；也不加 lint / type-check / 覆盖率步骤（项目里没有 ruff / mypy 配置，加了必然红）。

**部署**：仓库当前没有 Dockerfile 或 docker-compose.yml，部署方式是按「🚀 快速开始」用 uvicorn 启动，配置见「🔑 环境变量」：

```bash
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8010
```

- 进程启动时一次性加载配置（`get_settings()` 带 `lru_cache`），真实环境变量 > `.env` > 默认值；改完需重启。
- `INTERNAL_SECRET` 为空时带票据接口全部 fail-closed 401；`AGENT_SERVICE_TOKEN` 为空时反向调用 fail-closed（`/search` 直接 502）。
- 多 worker 部署时会话须用 `SESSION_BACKEND=redis`（否则 memory 各存各的）；向量/query 缓存与票据 nonce 仍是进程内的，压缩没有跨进程互斥（见「⚠️ 已知边界（如实）」）。
- 健康检查：`GET /health`（免票据）。

## ⚙️ 实现机制与取舍

### 🔁 有界工具循环与流式

- `/chat` 走 `app/agent/loop.py`：`system` 提示词 + 历史 + 本轮问题 → 模型；模型要求调工具时，执行后把结果以 `role=tool` 回灌，最多 **3 轮**（一次 `/chat` 上界 1+3=4 次模型调用，成本可算）。用满轮次仍未收敛时，再发一次只收文字的收口请求，即使又给 `tool_calls` 也忽略——否则「上限」形同虚设。
- 编排用 LangGraph `StateGraph`：三个节点 plan / act / finalize，条件边决定再问一轮还是收口；`recursion_limit` 按最坏路径换算为 `2 * max_rounds + 2`（最坏 `2 * max_rounds + 1` 个超步），单次 `/chat` 的模型调用次数有确定上界。模型调用只发生在 plan 和 finalize 里，调用上界 = `1 + max_rounds`。工具失败一律收敛为 `ok=false` 而不中断主流程。
- **流式每一轮只调一次模型**：`stream_final_answer` 每一轮（含带工具调用的轮）只调一次 `llm.stream_round(messages, tools=TOOL_SPECS)`，请求体带 `stream: true` + `stream_options: {"include_usage": true}`；文本 delta 立即下发，`delta.tool_calls` 按 index 累积 id/name/arguments（id/name 可被拆成多片，arguments 逐片拼接），轮末若无 `tool_calls` 就结束，否则执行工具继续下一轮；用满 `max_rounds` 后的 finalize 轮忽略 `tool_calls`（模型调用上界仍是 1+max_rounds）。同一轮同时吐文本与 `tool_calls` 时，已吐文本作为 preamble 保留并原样回灌 assistant content。旧写法（先非流式 `complete` 拿最终答案再 `complete_stream` 重说一遍）已删除——它会让直答请求打两次模型。`complete_stream` 签名保留，只过滤 `stream_round` 的文本增量；fake 模式仍走 `complete_stream` 旧路径（usage 为 0）。流式协议出现非法 JSON，或连接在 `data: [DONE]` 前结束时，直接抛上游错误，不落盘最终回答，也不发送 `done`。
- **有界重试**（`app/llm/client.py`）：`LLM_MAX_ATTEMPTS` 默认 3（1=不重试）；可重试 = 429 / 5xx / 超时 / 连接错，其他 4xx 与解析失败不重试（解析在重试循环之外）；指数退避 `backoff * 2**(attempt-1)` 上限 2s，`Retry-After` 整数秒也受 2s 上限；流式只在尚未吐 delta 前重试（已吐内容不重放）。usage 在末尾独立 chunk（`choices` 常为空）里取最后一次出现的值。
- 工具失败（上游超时 / 非 2xx / 结构不符 / 参数非法）一律收敛成中文 error JSON、`ok=false`，不向上抛异常；原因只进日志。单条工具结果超 2000 字会被截断，超出追加 `...(已截断)`。`search_products` 在工具层调用 `BM25Index.search_fused`（两路），不是线上 `/search` 的三路。
- 用户域工具由每次请求新建的 `UserScopedToolbox` 绑定票据里的 `user_id`（共享底座不存用户态）；模型参数里出现 `user_id` 等未知字段会被严格字段白名单拒绝；上游订单接口是 Java 只读 `/api/agent/trade-orders` 与 `/api/agent/after-sales`，带 `X-Agent-Token`，字段对齐 Java 的 Agent VO；只能查本人记录，不能支付、取消或修改。
- 会话只落 `user` + `assistant` 两条，工具往返不进历史（否则每轮上下文线性膨胀）；fake 模式（无 `LLM_API_KEY`）单次调用且不传 tools（不假装调工具）。

### 🔎 检索与评估

#### 三路 RRF：原文 BM25 + 泛化词 BM25 + 向量召回

**`POST /search` 现在走三路** `BM25Index.search_fused_three`（此前只有两路 `search_fused`；三路此前只接在离线评估 `--mode fused3` 上）。

- **第一路**：原文 token 的 BM25；
- **第二路**：泛化词（同义词 / 上下位 / 错别字纠正，见 `app/retrieval/synonyms.py`、`app/retrieval/expand.py`）的同源 BM25；
- **第三路**：向量余弦召回（见下）；
- 三路 RRF（k=60）**同权**融合（每路各 `1/(k+rank)`），`hits[].score` 仍是融合分量级（~0.03），**不是**余弦分、不是相关度百分比、**不可跨版本比较**；
- **名次深度固定 10**：每路只交前 10 名，所以 `top_k` 只截断长度、不参与排序，top-5 恒等于 top-10 的前 5 个；
- 融合池不足 `top_k` 时，按第一路完整 BM25 排序补位，补位项融合分记 0.0（`score == 0.0` 表示补位的尾部结果，不是异常）；
- `top_k` 取值 1–50，默认 10；`query` 原样回显，不 trim、不改写；
- 额外入口只新增签名：`search` / `search_fused` 一个字符都没改。

#### 第三路：向量召回

`BM25Index.search_fused_three` 在同一套 RRF 循环里再加一路**向量余弦**名次：

- 索引是 faiss `IndexFlatIP`（`app/retrieval/vector.py`）：向量先 L2 归一化，内积即余弦。**不用 chromadb**——它在本机（Windows + 它的 Rust binding）任何路径都起不来（`unable to open database file`），而这里只需要「归一化 + 内积 top-k」；
- Embedder 抽象在 `app/retrieval/embedding.py`：有 `EMBEDDING_API_KEY` 走 OpenAI 兼容的 `/embeddings`（默认 `BAAI/bge-m3`，1024 维），没有就走**确定性哈希向量**降级——纯标准库 blake2b 的有符号 hashing trick，不用内置 `hash()`（每进程加盐，跨进程对不上）。降级不是假装：`is_fake=True`，报告头会写「哈希降级，无语义能力」；
- 三路**同权**融合，名次深度同样是 10，补位规则与两路逐字一致。RRF 只按名次投票，所以向量路只能给候选**加票**、不能给已有命中**减票**——这正是 exact 组 R 得以守住 1.000 的原因；
- embedding key 与 `LLM_API_KEY` 是两件事：embedding 走独立的 `EMBEDDING_BASE_URL/embeddings`（默认复用同一 SiliconFlow 地址，但不复用 `LLM_API_KEY`）。

#### 两层缓存（`app/retrieval/vector_cache.py`）

线上 `/search` 每来一次就重建索引是不可接受的，所以两层缓存都用**同一套判据**：`CatalogIndex.docs()` 交出的 **list 对象身份**。这与 `_Bm25Cache` 的换代判据逐字一致，而一致是硬要求——`search_fused_three` 有文档集一致性守卫，BM25Index 与 VectorIndex 必须由**同一个 docs list** 构建，判据分叉就会抛 `ValueError`。

| 层 | 存在哪里 | 失效判据 | 代价 |
| --- | --- | --- | --- |
| 文档向量（faiss 索引） | `VectorCache._index`（进程内） | docs list 身份变化 / TTL 到期的目录刷新 | 全量 embed 一次（150 条 ≈ 2.6 秒、5 次 API 调用） |
| query 向量 | `CachedEmbedder` 的有界 LRU（256 条，TTL 300 秒） | 容量淘汰（LRU）/ TTL 过期 | 一次性 miss 才调上游 |

query 向量缓存**没有改 `vector.py`**：`VectorIndex.search` 每次都调 `self._embedder.embed([query])`，所以这里给 `VectorIndex` 传一个实现了同样契约（`embed / embed_one / dimension / is_fake / name`）的包装器 `CachedEmbedder`。文档向量也走同一层（换代时那 150 条会挤掉一部分 query 缓存，换代是低频事件）。

#### 首次请求不等 3 秒

文档向量**不在请求路径里同步建**，也不在 lifespan 里抢跑（那会让启动依赖上游目录）。做法是懒加载 + 后台线程：第一次 `/search` 发现没有本代索引 → 起一个 daemon 线程去建 → **本次请求照常返回两路结果**；建好之后同一份目录的后续请求自动走三路。lifespan 只做「造缓存对象 + 打降级 WARNING」，不碰网络。

#### embedding 失败时的降级策略（明确）

| 失败点 | 行为 | 后果 |
| --- | --- | --- |
| 文档向量建不起来（上游 5xx/超时/条数不符） | 该代目录**降级为两路**，WARNING 一行（带 traceback），状态记 `degraded`，**本代不再重试**；目录换代才重试 | `/search` 仍是 200 + 两路的正确结果 |
| 单次 query 的 embedding 失败（`UpstreamError`） | **该请求**降级两路，WARNING 一行；文档索引保持 `ready` | 该请求仍是 200 + 两路的正确结果 |
| 目录拉取失败（`CatalogIndex.docs()` 抛 `UpstreamError`） | **不降级**，仍是真实 HTTP 502 | 与向量无关：那是对调用方说假话 |

**降级不是空结果**：`indexed` 仍是真实条数，`hits` 仍是两路的真实命中，绝不把 embed 失败伪装成「没有商品」。

为什么选「降级两路」而不是「宁可 503 也要严格」：
- 两路结果**本身就是正确且可用**的（它是接入三路之前线上一直在跑的那条路），向量路只改善排序名次，不改变「哪些商品是对的」；
- 向量路的价值集中在**排序质量**（实测 MRR@10 0.939 → 0.952），不是召回数量（Recall@10 0.946 → 0.945，持平）。为一份「排序增强」把一次正常查询变成 503，等于用一个可用但排名略差的结果换一个不可用的结果；
- 反过来，静默降级也不行：所以每一类降级都有 WARNING，且**状态切换只在切换点打一行**（`log_transition`），运维据此能数出「今天退化了几次」，而不是被刷屏淹没。

代价（如实）：降级期间检索**排序质量回到两路水平**，而且**调用方完全看不出来**——响应体没有任何字段标注本次是两路还是三路。这是一次有意的取舍：Java 侧按五个字段逐字解析 `hits`，加一个 `route` 字段会动契约；代价是「这一轮退化了」只能从服务端日志发现。

#### 离线 IR 评估与实测数字

离线评估口径：150 条固定商品（`app/eval/fixture_catalog.py`）/ 100 条 query（exact 40 / partial 30 / paraphrase 30），指标 Recall@10 / NDCG@10 / MRR@10。

实测（同一份语料，fused vs bm25）：para-semantic（13 条真语义改写）**R 0.727 → 0.804**；exact 组 R 保持 **1.000**（N 0.997），partial 组 R 0.959 不变。

复现：
```
.venv\Scripts\python.exe -m app.eval.run_eval --mode bm25
.venv\Scripts\python.exe -m app.eval.run_eval --mode fused
.venv\Scripts\python.exe -m app.eval.run_eval --mode fused3
```

三路（`fused3`）在同一份语料、**真实 `BAAI/bge-m3` embedding** 下的实测：

| 指标 | 两路 `fused` | 三路 `fused3` | 差值 | 跨次稳定性 |
| --- | --- | --- | --- | --- |
| overall Recall@10 | 0.946 | 0.945 | **-0.001** | 三次跑完全一致 |
| overall NDCG@10 | 0.931 | 0.936 ~ 0.937 | +0.005 ~ +0.006 | 波动 ±0.001 |
| overall MRR@10 | 0.939 | **0.952 ~ 0.953** | **+0.013 ~ +0.014** | 波动 ±0.001 |
| paraphrase MRR@10 | 0.814 | **0.873 ~ 0.878** | **+0.059 ~ +0.064** | 波动 ±0.005 |
| para-semantic（13 条真语义改写）Recall@10 | 0.804 | 0.791 | **-0.013** | 三次跑完全一致 |
| exact 组 Recall@10 | 1.000 | 1.000 | 0 | 三次跑完全一致 |

> **为什么 MRR / NDCG 给区间而 Recall 给单值**：上游 `/v1/embeddings` 每次返回的向量**不是逐位相同**的——同一段文本连调三次，最大绝对误差约 `1.2e-3 ~ 2.3e-3`，余弦相似度 0.99996。这点抖动足以让个别名次互换，于是 NDCG/MRR 会动 ±0.001 ~ 0.005；而 Recall 只看「有没有进前 10」，名次互换不影响它，所以三次完全一致。这也是本仓库所有向量数字都标注区间的理由：给一个精确到小数点后三位的单值，等于把上游的浮点噪声当成结论。

**结论：向量路改善的是排序名次，不是召回数量。** MRR@10 涨了 0.013（语义改写组涨 0.059），说明正确的商品被排得更靠前；而 Recall@10 基本持平、para-semantic 甚至略降 0.013，说明词面两路本来就已经把相关商品召回了，「还能再发现多少」这条路已经走到头——10 个位置装不下 24 条期望命中时，任何一路都救不了。

**哈希降级的对照（无 key 时）**：para-semantic R 0.772 / N 0.706 / M 0.723，低于两路。哈希向量没有语义能力，那一行数字只证明三路管线通了，不代表任何语义收益——两行必须分开看，不能混为一谈。

**限制（如实）**：词表只有 22 个键（同义 12 / 上位 4 / 错别字 6，共展开 23 个词），只在 150 条自建语料上评估过，**不是线上流量**；向量路的数字来自真实 `BAAI/bge-m3`（`/v1/embeddings`，1024 维），但只有这一份语料、这一种 embedding 模型，没有做过多模型或大规模对照。

#### 生成侧评估（真实 key 实测）

`app/eval/run_gen_eval.py`：22 条用例（direct 12 / empty 6 / chitchat 4），规则判定三类硬指标——id 越界率、价格越界率、工具使用率，不用 LLM-as-Judge；工具返回集合由 `ToolHarvest` 在工具层拦截收集（不能只看最终答案：编造的 id 与真实存在的 id 长得一样）。商品目录用 `FixtureToolbox`（用 150 条 fixture 商品建 `BM25Index`，shape 对齐 `CatalogToolbox`，参数校验与错误收敛复用同一语义），不依赖 Java 服务。

2026-12 用真实 key（`model=deepseek-flash`，OpenAI 兼容上游）跑过 `python -m app.eval.run_gen_eval`：

| 项 | 实测 |
| --- | --- |
| 用例数 | 22 条 |
| id 守界率 / 价格守界率 / 工具使用率 | 全 **1.000** |
| usage | input=85506 / output=6853 / total=92359 |
| 每用例均值 | input=3886.6 / output=311.5 / total=4198.1 |
| 工具调用 | 37 次（1.68/例） |
| 总耗时 | 318.20s（14.46s/例） |
| 失败明细 | 0 |

> 之前不完整数字 input=85652 / output=6860 是修流式 usage 漏账前的，已废弃，不要引用。

局限（如实）：**单次运行、单模型、公开商品域 FixtureToolbox（不是 Java `/api/agent` 真目录，不是线上流量）；用户域工具（`query_my_orders` / `query_my_after_sales`）的真实上游未在真 key 下验证**。

### 🔐 内部票据格式（与 Java `InternalTicketSigner` 逐字一致）

``{userId}.{ts}.{nonce}.{hexHmacSha256}``
签名原文 = `userId + "\n" + ts + "\n" + nonce`（末尾无换行），HMAC-SHA256，小写 hex。
ts 为 Unix 秒，容差 ±300s；`INTERNAL_SECRET` 为空时 fail-closed（全部 401）；nonce 去重是**单进程内存**实现，多 worker 下不构成跨进程防重放。

### 刻意不做

以下取舍与 `AGENTS.md` 第 2 节一致，理由写在对应模块的 docstring 里，不是漏做：

- **不引 chromadb**：它在本机（Windows + 它的 Rust binding）任何路径都起不来（`unable to open database file`），而这里只需要「归一化 + 内积 top-k」（`app/retrieval/vector.py` 的 faiss `IndexFlatIP`；`requirements.txt` 注释同源）。
- **不用 OpenAI 官方 SDK**：`httpx` 直接打 HTTP，少一层版本耦合，也让 `complete_stream` 的 SSE 解析自己可控（`app/llm/client.py`）。
- **不用 LangChain 的 Memory / Retriever 封装**：`LangGraph` 只用 `StateGraph`，检索与记忆都是自己写的，便于解释每一行为什么这么写。
- 不做（有意）：多智能体 / A2A / 向量库 / MCP 的 HTTP·SSE 传输 / 关系库持久化。理由写在对应模块的 docstring 里，不是漏做。

## 📡 接口清单

本服务只被 Java 后端调用（浏览器不直连）；`/chat` 与 `/search` 必须带 `X-Internal-Ticket`，`/health` 免票据。

| 入口 | 方法 | 票据 | 说明 |
| --- | --- | --- | --- |
| `POST /chat` | POST | `X-Internal-Ticket` | 同步 JSON 信封；请求体多传 `stream: true` 时改走 SSE（见下） |
| `POST /search` | POST | `X-Internal-Ticket` | 三路 RRF 商品检索 |
| `GET /health` | GET | 免票据 | 探活与状态 |
| MCP stdio | — | — | `python -m app.mcp.server`：JSON-RPC 2.0 的 `initialize` / `tools/list` / `tools/call`，协议版本 `2025-06-18`，仅公开商品域两个只读工具 |

### POST /chat

头：`X-Internal-Ticket`（必需）、`X-Trace-Id`（可选）
体（额外字段一律 422）：`{"message": "...", "session_id": null, "trace_id": null}`；`stream` 也可传（bool，默认 `false`）
**请求体里没有 user_id**，用户身份只能来自票据。

成功 200：
```json
{"code":0,"message":"ok","data":{"answer":"...","session_id":"<uuid4>","tool_calls":[{"name":"search_products","arguments":"{\"query\":\"跑步鞋\"}","ok":true}],"usage":{"input":12,"output":34,"total":46},"sources":[{"product_id":45,"title":"...","tool":"search_products"}]}}
```

`tool_calls` 是本次回答实际发生的工具调用审计（`ok=false` 表示工具失败但对话继续）。`data.sources` 是本次引用到的商品，从工具实际返回提取，字段为 `product_id` / `title` / `tool`（见 `app/agent/sources.py`）。

- 票据问题 → 真实 **401** `{"code":401,"message":"internal ticket 无效或已过期","data":null}`
- 上游模型问题 → 真实 **502** `{"code":502,"message":"上游模型暂时不可用","data":null}`

### POST /search

头：`X-Internal-Ticket`（必需）
体（额外字段一律 422）：`{"query": "...", "top_k": 10, "trace_id": null}`
`top_k` 取值 1–50，默认 10；`query` 原样回显，不 trim、不改写。

`hits[].score` 是**三路 RRF 融合分**（量级 ~0.03；接入向量路之前为两路），只用于排序与展示：它不是相关度百分比，也**不可跨版本比较**。`score == 0.0` 表示该条只是为凑满 `top_k` 补位的尾部结果，不是异常。详见「⚙️ 实现机制与取舍 · 检索与评估」。

### GET /health（免票据）

`{"ok":true,"llm":"real|fake","version":"0.1.0","sessions":"memory|redis","search":"ready|empty","vector":"real|fake|off","vector_state":"idle|building|ready|degraded"}`

### POST /chat 的 SSE 流（`stream=true`）

- 请求体多一个 `stream: true`（默认 `false` 时上面 JSON 信封形状不变）；响应 `text/event-stream`，头部 `Cache-Control: no-cache`、`X-Accel-Buffering: no`。
- 每帧形如 `data: <JSON>`，帧与帧之间以空行分隔（即 `data: <json>\n\n`），三种 `type`：

  - `{"type":"delta","text":"..."}` —— 增量文本，可能多帧；
  - `{"type":"done","session_id":"...","tool_calls":[...],"usage":{...},"sources":[...]}` —— 收尾；**会话已落盘之后才吐**，是「回答完整 + 已保存」的唯一信号；
  - `{"type":"error","message":"上游模型暂时不可用"}` —— 流中途上游失败，发完即结束（不再发 done）。

- 流式每一轮（含带工具调用的轮）都只调一次 `stream_round`（详见「⚙️ 实现机制与取舍 · 有界工具循环与流式」）；`done` 里的 `tool_calls`（name / arguments / ok）、`usage`（input / output / total）、`sources` 与同步信封同源；`sources` 由 `extract_sources(traces)` 从工具实际返回提取，流式与非流式两条路径用同一个函数。

## ⚠️ 已知边界（如实）

以下都是当前实现的真实局限，不是待办清单的美化；正文里已有解释的保持原意。

- **真实生成侧评测的范围有限**：2026-12 用真实 key（model=deepseek-flash，OpenAI 兼容上游）跑过 `python -m app.eval.run_gen_eval`，22 条用例三率（id 守界率 / 价格守界率 / 工具使用率）全 1.000，usage input=85506 / output=6853 / total=92359（每用例均值 input=3886.6 / output=311.5 / total=4198.1），工具调用 37 次（1.68/例），总耗时 318.20s（14.46s/例），失败明细 0。局限：**单次运行、单模型、公开商品域 FixtureToolbox（不是 Java `/api/agent` 真目录，不是线上流量）；用户域工具（`query_my_orders` / `query_my_after_sales`）的真实上游未在真 key 下验证**。之前不完整数字 input=85652 / output=6860 是修流式 usage 漏账前的，不要引用。
- **真实生成侧评测为单次运行、未做多次采样统计**；**preamble（某轮同时吐文本又带 `tool_calls`）会进最终落盘 answer，没有额外去重/截断**；**fake 模式仍走 `complete_stream` 旧路径（usage 为 0）**。
- **目录索引的真实端到端已跑通，但只跑过一次单机验证**：2026-12 在本机用 Docker Compose 起 MySQL / Redis / RocketMQ 后，`CatalogClient.fetch_all()` 按 `limit`/`offset` 从真实 `trademall /api/agent/products` 拉到 **6 条在售商品**（`/search` 返回 `indexed=6`），`search_products` 对「耳机」「降噪耳机」「机械键盘」「充电」分别返回 3 / 3 / 3 / 2 条。局限：种子数据的商品**没有 SKU**（`sku_count` 全 0、`min_price` 全 `null`），所以价格与规格字段在这条链路上从来没有真实值，只有 `title` / `description` 有；也不是线上流量。
- 检索质量只在自建 150 条语料上测过，不是线上流量。
- 向量召回已在真实 `BAAI/bge-m3` 下评估过：**MRR@10 0.939 → 0.952~0.953、paraphrase MRR 0.814 → 0.873~0.878**，但 **Recall@10 持平（0.946 → 0.945）、para-semantic R 略降（0.804 → 0.791）**。所以准确的说法是「改善排序、没改善召回」，任何「提升了召回率」的表述都与实测不符。
- **上游 embedding 不是确定性接口**：同一文本连调三次向量最大绝对误差 `~1.2e-3`，余弦 0.99996。因此向量路相关的 NDCG/MRR 每次跑会浮动 ±0.001~0.005，**不要用单次结果做小数点后三位的断言**；Recall 不受影响（名次互换不改变是否进前 10）。
- 哈希降级模式（无 `EMBEDDING_API_KEY`）也保留可跑：此时 `fused3` 的 para-semantic R 是 0.772，**低于**两路。这一行只证明管线通了，不能当作语义收益，两行不能混看。
- faiss 索引是进程内、**不持久化**的：进程重启后第一次 `/search` 会重新 embed 一遍全量商品。150 条无感，量大时需要落盘 + 增量更新，那还没做。
- **降级对调用方不可见**：`/search` 的响应体没有「本次走的是两路还是三路」的字段（`hits` 只有五个字段，Java 侧逐字解析）。发现降级只有两条路：服务端日志（WARNING + 状态切换行）、以及自己比对两路/三路的排名差异。
- **哈希降级在生产里只会「看起来一切正常」**：没配 `EMBEDDING_API_KEY` 时向量路照跑，但它只有字面重叠能力。启动日志会有一行醒目 WARNING（`is_fake=True`），除此之外**没有别的线上自检手段**——`/health` 没有暴露 `is_fake`。
- **上下文压缩的阈值是估出来的，不是测出来的**：`DEFAULT_THRESHOLD=12` / `DEFAULT_KEEP_RECENT=6` 是按「每轮 2 条消息、窗口 20 条」和一次摘要调用的固定开销推出来的，**没有**在真实流量上做过「压缩 vs 不压缩谁更省」的对照实验。阈值必须严格小于 `SESSION_WINDOW`，否则存储层先把历史裁到窗口以内、压缩一次都不会触发。压缩跳过 fake 模式（没有 key 时不伪造摘要）；压缩失败或返回空摘要时保留旧摘要与旧游标，本轮仍按 `trim_window` 截最近 6 条交给模型。
- **MCP Server 只做过 stdio，且仍无真实 MCP 客户端**：协议层（JSON-RPC 2.0 帧、`initialize` 回 `protocolVersion 2025-06-18`、schema 与 `TOOL_SPECS_PUBLIC` 同源、错误码）有单测，也在真实上游下喂过三帧（`initialize` / `tools/call search_products` / `tools/call get_product_detail`，返回 `count=3`、商品 `9001` 的详情），stderr 无异常。但**没有任何真实 MCP 客户端**（Claude Desktop 等）接过它，只有自己写的 subprocess 测试跑过这三帧；而且那三帧是**手工喂 stdin 的一次性验证**，不在 CI 里，CI 仍只跑离线单测。
- **压缩只在 `/chat` 生效，且发生在应用层**：会话存储里落盘的仍是窗口内的原始历史，摘要与覆盖游标另起一个 key 存在同一个 store（`<session_key>:compaction`）。Redis 后端下摘要随会话跨 worker 共享；memory 后端仍是进程内各存各的。压缩没有跨进程互斥：同一会话的两个请求同时越线时会各压一次，后写的 state 覆盖先写的（覆盖游标取自各自读到的历史长度）。
- **query 向量缓存是进程内的**：多 worker 部署时每个 worker 各有一份 256 条的 LRU，命中率按 worker 数打折；跨进程共享（Redis）那还没做。
- **文档向量和 query 向量共用同一份 256 条 LRU**：目录有 N 条商品时，稳态下留给 query 的槽位只有 `256 - N`。N=150 时约 106 个 query 槽位够用；若线上目录涨到几百上千条，文档向量会开始把 query 缓存挤出去（正确性不受影响，只是命中率下降）——届时应把两层缓存拆成独立容量，那需要在 `VectorIndex` 上开一个旁路，还没做。
- **文档向量命中率依赖目录 TTL**：`CATALOG_CACHE_TTL_SECONDS`（默认 300 秒）到期后 `CatalogIndex` 会交出一份**新的 list**，向量索引随之整份重建——TTL 设得太短会让「每 5 分钟重新 embed 一次全量商品」变成常态。
- `.env` 加载是**进程启动时一次性**的（`get_settings()` 带 lru_cache），改完 `.env` 必须重启进程才生效；优先级为 真实环境变量 > `.env` > 默认值。

## ❓ 常见问题

**为什么不用 OpenAI 官方 SDK？**
`httpx` 直接打 HTTP，少一层版本耦合，也让流式 SSE 解析（`stream_round` 的文本 delta、`delta.tool_calls` 按 index 累积、末尾独立 usage chunk、`Retry-After` 与有界重试）自己可控（`app/llm/client.py`）。代价是协议解析与重试要自己写并自己测（见 `tests/test_llm_retry.py`、`tests/test_stream_round.py`）。

**为什么不用 chromadb？**
它在本机（Windows + 它的 Rust binding）任何路径都起不来（`unable to open database file`），而这里只需要「归一化 + 内积 top-k」：faiss `IndexFlatIP` + numpy 足够（`app/retrieval/vector.py`），150 条语料暴力全扫即可。

**为什么不用 LLM-as-Judge？**
生成侧护栏判的是「答案里的 id 与价格有没有越出工具实际返回」，这是可规则判定的硬指标；LLM-as-Judge 多一次模型调用、结论不可复现，还会把「裁判模型」的不确定性混进指标。所以 `app/eval/gen_metrics.py` 用工具层拦截出来的 `returned_ids` / `returned_prices` 做规则判定（`ToolHarvest`）。

**为什么 RRF 用名次、三路同权？**
BM25 无上界、余弦在 0~1，量纲不可比；按名次投票（`1/(k+rank)`，k=60，depth=10）天然消掉量纲。也不要用 100 条 query 去拟合权重——那是拿尺子调尺子。向量路只能给候选加票、不能给已有命中减票，这是 exact 组召回得以守住 1.000 的原因（实测见「⚙️ 实现机制与取舍 · 离线 IR 评估与实测数字」）。注意：接入向量路改善的是排序（MRR/NDCG），不是召回（Recall 持平），不要写成「提升了召回率」。

**流式为什么每轮都走 `stream_round`，而不是先非流式拿答案再 `complete_stream` 重说一遍？**
旧写法会让直答请求打两次模型（输出 token ×2、首字延迟 ≈ 一次完整生成 + 一次流式生成）。现在每一轮（含带工具调用的轮）只调一次 `stream_round(messages, tools=TOOL_SPECS)`：文本 delta 立即下发，`delta.tool_calls` 按 index 累积；轮末有 `tool_calls` 就执行工具继续下一轮，否则结束；用满 `max_rounds` 后的 finalize 轮忽略 `tool_calls`。同一轮同时吐文本与 `tool_calls` 时，已吐文本作为 preamble 保留并原样回灌 assistant content。`complete_stream` 签名保留，只过滤 `stream_round` 的文本增量。

**多 worker 部署时会话与压缩怎么办？**
`memory` 后端进程内各存各的（重启即失忆、多 worker 互相看不见），多 worker 需用 `SESSION_BACKEND=redis`；Redis 后端下会话历史与 `<session_key>:compaction` 摘要随会话跨 worker 共享。但压缩没有跨进程互斥：同一会话的两个请求同时越线时会各压一次，后写的 state 覆盖先写的；query 向量缓存、票据 nonce 去重也仍是进程内的。这些都在「⚠️ 已知边界（如实）」里，未做的在「🗺 路线图」。

**为什么模型调用有重试，但解析失败不重试？**
可重试的是暂时性故障：429 / 5xx / 超时 / 连接错；其他 4xx 与响应结构不符 / 非法 JSON 属于确定性错误，再打一次只会得到同样的结果，所以解析在重试循环之外。流式只在尚未吐 delta 前重试——一旦用户已经看到内容，重放整条流会让同一段话出现两遍。指数退避 `backoff * 2**(attempt-1)` 上限 2s，整数秒 `Retry-After` 也受 2s 上限；总尝试次数由 `LLM_MAX_ATTEMPTS` 控制（默认 3，1=不重试）。

**为什么引用溯源不能让模型自己标注？**
模型标的 id 可能是编的。`extract_sources(traces)` 的签名里没有 answer 参数，物理上拿不到模型输出，只读 `ok=True` 的商品域工具 trace 的 `ToolTrace.result`；生成侧护栏与 sources 读的是同一份工具返回，避免「护栏说越界、sources 却列出来」的自相矛盾。

## 🗺 路线图

只列当前真实未做的：

- [ ] 跨进程压缩互斥：同一会话并发越线时只压一次（当前后写的 `CompactionState` 会覆盖先写的）。
- [ ] 向量索引持久化与增量更新：当前 faiss 索引进程内、不持久化，进程重启后第一次 `/search` 重新 embed 全量商品；同时把文档向量与 query 向量拆成独立容量。
- [ ] 用户域工具真 key 评测：`query_my_orders` / `query_my_after_sales` 的真实上游调用未在真 key 下验证（当前真实 key 只跑过公开商品域 FixtureToolbox）。

## 🙏 致谢

感谢以下开源项目：FastAPI、uvicorn、Pydantic、httpx、Redis、numpy、FAISS、LangGraph、pytest，以及所有测试工具的作者。

## 📄 License

本项目采用 MIT License，详见 [LICENSE](LICENSE)。
