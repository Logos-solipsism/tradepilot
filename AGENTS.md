# AGENTS.md · tradepilot 仓库约束

给在这个仓库里动代码的人（和 AI）看的规则。**先读这一页，再改代码。**
这里每一条都对应仓库里真实存在的约束，不是通用建议；与本文件冲突的做法以本文件为准。

---

## 1. 边界：只在这个仓库里干活

- 根目录是 `E:\my-project\tradepilot`。**不要读、不要写、不要「顺手修一下」任何同级目录**（`trademall`、`offermate`、`xhblogs` 等）。
- 唯一例外：核对跨语言契约（HMAC 票据、`/api/agent/**` 字段）时，**只读** `trademall` 对应文件，不许改。
- 日志、临时脚本放被 `.gitignore` 覆盖的位置，不要落到仓库根目录。
- 不提交 `.env`、真实 API Key。

## 2. 依赖：每条都要能说出为什么

- `requirements.txt` 是唯一依赖来源，**新增必须写明理由**。
- **刻意不引 chromadb**：它在本机（Windows + Rust binding）任何路径都起不来（`unable to open database file`），而这里需要的只是「暴力全扫 + 余弦 top-k」。
- **刻意不用 OpenAI 官方 SDK**：`httpx` 直接打 HTTP，少一层版本耦合，也让 `complete_stream` 的 SSE 解析自己可控。
- 不用 LangChain 的 Memory / Retriever 封装：`LangGraph` 只用 `StateGraph`，检索与记忆都是自己写的，便于解释每一行为什么这么写。

## 3. 构建与测试

```bash
.venv\Scripts\python.exe -m pytest -q        # 唯一验收命令，全离线
.venv\Scripts\python.exe -m app.eval.run_eval   # 检索评估（需要真实 embedding key）
```

- **测试数基线 483（33 个 test_*.py），只许增不许减。** 不要为了跑绿删断言或 `@pytest.mark.skip`。
- 测试**不联网**：LLM 用 stub（`is_fake` / 自定义 fake client），embedding 在没 key 时走 fake 路径。
- 改任何代码后都要跑 `pytest -q`。

## 4. 检索：指标口径不许含糊

- 三路召回：原文 BM25 + 泛化词 BM25 + 向量（faiss `IndexFlatIP`，bge-m3 1024 维），融合用 **RRF（k=60，depth=10，top_k=10）**。
- **RRF 用名次不用分数**，因为 BM25 无上界、余弦在 0~1，量纲不可比；也不要用 100 条 query 去拟合权重。
- 实测结论必须按原样引用，不许美化：
  - 接入向量路后 **MRR@10 0.939 → 0.952~0.953**、paraphrase MRR **0.814 → 0.873~0.878**
  - 但 **Recall@10 持平（0.946 → 0.945）**、para-semantic R 略降（0.804 → 0.791）
  - 所以准确说法是「**改善排序、没改善召回**」。任何「提升了召回率」的表述都与实测不符。
- **上游 embedding 不是确定性接口**：同一文本三次调用向量最大绝对误差 `~1.2e-3`，余弦 0.99996。向量路相关的 NDCG/MRR 每次跑浮动 ±0.001~0.005，**不要用单次结果做小数点后三位的断言**；Recall 不受影响。

## 5. 评估集：它自己也会腐化

- `app/eval/labels.py`（100 条 query）与 `app/eval/gen_cases.py`（22 条生成侧用例）是**尺子**，不是数据。
- **先写期望，再跑真实结果**；不许跑完看结果再改期望。
- 三道自动检查必须保持：改写组字面重合须低、原词组反向须高、改写组不得是标题子串。
- 用例条数与分组（direct 12 / empty 6 / chitchat 4）被测试钉住——删用例会让测试红，这是有意的。

## 6. Agent：有界，不是自主

- `LangGraph` 的 `StateGraph` 三节点（plan / act / finalize），`recursion_limit` 按**最坏路径**换算，使单次请求模型调用次数有确定上界。
- 工具是**只读**的（`search_products` / `get_product_detail` 等），不许加写操作。
- 模型输出兜底是硬规则：空结果明示 `count=0` 禁止编造、缺失字段返回 `null` 不拿默认值顶替、工具失败收敛为 `ok=false` 而不中断主流程。
- **流式每一轮都只调用模型一次**：`stream_final_answer` 的每一轮（含带工具调用的轮）都走 `stream_round`（`stream_options.include_usage`，按 index 拼 `delta.tool_calls`）；一轮结束若累积出 `tool_calls` 就执行工具继续，否则结束。不再有「非流式先拿答案、再开流重说一遍」。同一轮同时吐文本与 `tool_calls` 时，已吐文本作为 preamble 保留，并把该轮 content 原样回灌 assistant 消息。非流式 `complete()` 路径不变。
- `done` 帧必须**在会话落盘之后**才吐，它是「回答完整 + 已保存」的唯一信号。

## 7. 安全：票据与 Java 侧逐字一致

- `X-Internal-Ticket` 格式：`{userId}.{ts}.{nonce}.{hexHmacSha256}`，签名文本 `userId + "\n" + ts + "\n" + nonce`，±300s，nonce 一次性。
- **`INTERNAL_SECRET` 为空时 fail-closed**（拒绝而不是放行）。
- 请求体 `extra="forbid"`：带多余字段（尤其 `user_id`）会被 422。用户身份只能来自票据。
- 改签名逻辑必须同步改 Java 的 `InternalTicketSigner`，两边要能逐字对上。

## 8. 观测：打点不能变慢

- `app/observability/timing.py` 用 `perf_counter()` + 往 list append 小 dict，**零 IO、零锁**；整行 JSON 只在请求收尾打一次。
- 不传 recorder 时 `span()` 返回空实现，既有直调路径零成本。
- 计时期用**单调时钟**，不受系统时间调整影响。

## 9. 代码风格

- 包结构：`app.{agent,api,config,eval,llm,mcp,observability,retrieval,security,session,tools}`。新模块放进职责一致的包。
- **注释用中文，解释「为什么」而不是「做了什么」**；关键取舍要写清被否决的方案及原因。
- 异步一律 `async`/`await`，不要在协程里调阻塞 IO。
- 配置全部走 `app/config.py` 的 `Settings`，不要在业务代码里直接读 `os.environ`。

## 10. 文档是契约

- `README.md` 的「已知边界（如实）」是**对真实局限的披露，不得删改、弱化或美化**。新局限可以加，旧的不能删。
- 里面每一条都要保持真实。比如「生成模型只在 fake 模式下跑过」「本机无 MySQL，目录索引只有 mock 级证据」——**这些不是待办，是事实披露**。
- 不要编造没跑过的数字，也不要拿「看起来合理」的估算值冒充实测。
