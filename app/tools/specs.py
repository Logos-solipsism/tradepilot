"""模型可调用的只读工具定义（OpenAI function calling 形状）。

拆成两组：
- 商品域（公开）：只依赖商品目录，MCP Server 也能暴露；
- 用户域（需要票据上下文）：必须绑定当前登录用户，MCP 没有票据，不能暴露。

工具名、参数约束、description 是模型选工具的唯一依据，所以都集中在这里，并与
工具层的实现分开，避免"schema 说一套、校验做一套"。
"""

from __future__ import annotations

# 单个工具结果回灌给模型的字符上限（理由见 catalog_tools 模块 docstring）
MAX_TOOL_RESULT_CHARS = 2000
TRUNCATED_SUFFIX = "...(已截断)"

DEFAULT_TOP_K = 8
MAX_TOP_K = 20
MAX_QUERY_CHARS = 200

TOOL_SEARCH = "search_products"
TOOL_DETAIL = "get_product_detail"
TOOL_MY_ORDERS = "query_my_orders"
TOOL_MY_AFTER_SALES = "query_my_after_sales"

# 与 Java 侧 AgentCatalogQueryService.AFTER_SALE_STATUSES 逐字一致
AFTER_SALE_STATUSES: tuple[str, ...] = (
    "APPLIED",
    "APPROVED",
    "REJECTED",
    "REFUNDED",
)

TOOL_SPECS_PUBLIC: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": TOOL_SEARCH,
            "description": (
                "按自然语言关键词搜索在售商品，只读。"
                "用户问有没有某类商品、要推荐、要比价时用它。"
                "如果用户问的是自己已经买过的订单（买了什么、到哪了）或退款/售后进度，"
                "应改用 query_my_orders 或 query_my_after_sales，不要用本工具。"
                "返回命中商品的 id、标题、最低价（单位：分）与 SKU 数量；"
                "count 为 0 表示确实没有匹配商品，不要自行编造。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_QUERY_CHARS,
                        "description": "搜索关键词，通常是用户原话里的商品需求，不要带寒暄",
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_TOP_K,
                        "default": DEFAULT_TOP_K,
                        "description": f"返回条数，默认 {DEFAULT_TOP_K}，最多 {MAX_TOP_K}",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": TOOL_DETAIL,
            "description": (
                "按商品 id 查详情与全部在售 SKU，只读。"
                "需要具体规格、价格或库存时用它，product_id 必须来自 search_products 的结果，"
                "不要自己编 id。返回价格单位是分。"
                "若用户问的是自己订单的物流、金额或退款到账，应改用 query_my_orders "
                "或 query_my_after_sales；本工具只查在售商品目录。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "product_id": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "商品 id，来自 search_products 返回的 items[].id",
                    }
                },
                "required": ["product_id"],
                "additionalProperties": False,
            },
        },
    },
]

TOOL_SPECS_USER: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": TOOL_MY_ORDERS,
            "description": (
                "查询当前登录用户自己名下的普通商品订单，只读；可按 order_no 精确查一单，"
                "不传则列出最近若干单。用户问「我上次买的那双鞋到哪了」「我最近下过什么单」"
                "「这笔订单发货了吗」时用它。要找可买的商品、比价或查规格库存，"
                "用 search_products 或 get_product_detail，不要用本工具。"
                "返回 count 与订单列表 items：每单含 order_no、status、金额（单位：分）、"
                "下单/支付/发货/完成时间和商品明细（product_id、sku_id、sku_code、spec_desc、"
                "price、quantity、item_amount）。看不到其他用户的订单，也不能支付、取消或修改订单；"
                "count 为 0 表示确实没有匹配的本人订单，不要自行编造。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_no": {
                        "type": "string",
                        "minLength": 1,
                        "description": "订单号，精确匹配；不传则返回当前登录用户最近的若干条订单",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": TOOL_MY_AFTER_SALES,
            "description": (
                "查询当前登录用户自己名下的退款/售后单，只读；可按 order_no、status 过滤，"
                "不传过滤条件则列出最近若干条。用户问「我退的钱到账了吗」「这笔订单的退款/售后进度」"
                "时用它。要查在售商品详情、规格、价格或库存，用 get_product_detail，不要用本工具。"
                "status 只能是 APPLIED（已申请）、APPROVED（已同意）、REJECTED（已拒绝）、"
                "REFUNDED（已退款）。返回 count 与 items：每条含 after_sale_no、order_no、"
                "amount（单位：分）、reason、status、remark、refund_time、create_time。"
                "看不到其他用户的售后单，也不能申请、取消或修改售后；"
                "count 为 0 表示确实没有匹配的本人售后单，不要自行编造。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_no": {
                        "type": "string",
                        "minLength": 1,
                        "description": "订单号，精确匹配该订单下的售后单；不传则不过滤订单",
                    },
                    "status": {
                        "type": "string",
                        "enum": list(AFTER_SALE_STATUSES),
                        "description": "售后状态，只能是 APPLIED / APPROVED / REJECTED / REFUNDED；不传则不过滤状态",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
]

# /chat 给模型看的完整清单（商品域 + 用户域）
TOOL_SPECS: list[dict] = [*TOOL_SPECS_PUBLIC, *TOOL_SPECS_USER]
