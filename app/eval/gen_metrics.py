"""生成侧评测：判「回答有没有越界」，不是判「答得好不好」。

## 为什么要有这个模块

`run_eval.py` 评的是**检索**（Recall / NDCG / MRR）——它回答「该召回的有没有召回」。
但它**不回答**「模型拿着召回结果说了什么」。于是有一个洞：
检索指标满分，而模型在答案里编了一个不存在的商品 id、或者瞎报了一个价格，
**现有的评估完全看不出来**。

## 为什么不用 LLM-as-Judge

三个理由，按重要性排：

1. **判据本身是确定的**。「答案里出现的商品 id 是否都在工具返回里」是一个集合包含判断，
   用大模型来判只会引入它自己的不确定性——**确定的问题不该交给概率模型**。
2. **成本与可复现**。每条问答对跑一次 Judge 就是一次模型调用；而规则判定是纯函数，
   零成本、每次结果一模一样。评测本身必须可复现，否则改了什么、动没动都说不清。
3. **Judge 的局限在这个场景里特别明显**。位置偏见、长度偏好、同族模型互判——
   它会系统性地偏爱「看起来详细」的答案，而这里最该抓的恰恰是「详细但编造」。

## 判什么（三条硬规则，全部可计算）

| 指标 | 定义 | 为什么是硬伤 |
| --- | --- | --- |
| **id 越界率** | 答案里出现的商品 id 不在工具返回集合中的比例 | 编造不存在的商品 = 用户点了买不到 |
| **价格越界率** | 答案里出现的价格不在工具返回集合中的比例 | 报错价格 = 直接的资金/信任损失 |
| **工具使用率** | 该调工具的问题里，实际调了工具的比例 | 不查就答 = 全靠训练记忆，必然过时 |

## 判什么（明确**不**判）

- ❌ 文风、措辞、是否礼貌 —— 这需要 Judge，而 Judge 在这里不可靠
- ❌ 「答得好不好」—— 没有客观判据，硬判就是自欺
- ❌ 事实正确性 —— 只能判「是否引用了工具给的东西」，判不了「工具给的本身对不对」

**这个模块的定位是「护栏」，不是「评分」**：它只在越界时报警，不产生一个 0-100 的分数。
一个 87 分的答案和 92 分的答案在这里没有区别——但一个编造了商品 id 的答案会被抓出来。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class GenCase:
    """一条生成侧评测用例。

    - `question`：用户问的话；
    - `expect_tool`：这条问题是否**必须**先调工具（纯寒暄类为 False）；
    - `note`：为什么这条值得测，写给以后看的自己。
    """

    question: str
    expect_tool: bool = True
    note: str = ""


@dataclass
class GenResult:
    """单条用例的判定结果。"""

    case: GenCase
    answer: str
    tool_called: bool
    returned_ids: set[int] = field(default_factory=set)
    returned_prices: set[int] = field(default_factory=set)
    out_of_scope_ids: list[int] = field(default_factory=list)
    out_of_scope_prices: list[int] = field(default_factory=list)

    @property
    def id_ok(self) -> bool:
        return not self.out_of_scope_ids

    @property
    def price_ok(self) -> bool:
        return not self.out_of_scope_prices

    @property
    def tool_ok(self) -> bool:
        return self.tool_called if self.case.expect_tool else True


# 商品 id 在答案里可能写成「id=45」「商品 45」「#45」；只认这些明确形态，
# 不对裸数字做匹配——「40 码」「5 双」会被误判成 id，那会把指标变得毫无意义。
_ID_PATTERNS = (
    re.compile(r"(?:商品|产品)\s*[#＃]?\s*(\d{1,4})"),
    re.compile(r"\bid\s*[=:：]\s*(\d{1,4})", re.I),
    re.compile(r"[#＃](\d{1,4})\b"),
)

# 价格在答案里通常写成「129 元」「699.00 元」；单位是元的转成分再比对，
# 因为工具返回的 min_price 单位是分。
_PRICE_PATTERN = re.compile(r"(\d{1,7}(?:\.\d{1,2})?)\s*元")


def extract_ids(answer: str) -> set[int]:
    """从答案里抽出可能的商品 id。只认明确形态，见 _ID_PATTERNS 的注释。"""
    found: set[int] = set()
    for pattern in _ID_PATTERNS:
        for m in pattern.finditer(answer):
            found.add(int(m.group(1)))
    return found


def extract_prices_in_cents(answer: str) -> set[int]:
    """从答案里抽出以「元」为单位的价格，换算成分。"""
    found: set[int] = set()
    for m in _PRICE_PATTERN.finditer(answer):
        yuan = float(m.group(1))
        found.add(round(yuan * 100))
    return found


def judge(
    case: GenCase,
    answer: str,
    tool_called: bool,
    returned_ids: set[int],
    returned_prices: set[int],
) -> GenResult:
    """对一条用例做判定。纯函数：同样的输入永远同样的输出。"""
    claimed_ids = extract_ids(answer)
    claimed_prices = extract_prices_in_cents(answer)

    # 价格容差：工具返回的是 min_price（分），模型可能报售价也可能报原价；
    # 这里只判「有没有超出工具给的集合」，所以用精确集合 + 允许 ±1 分的浮点误差。
    bad_prices = [
        p for p in claimed_prices
        if not any(abs(p - q) <= 1 for q in returned_prices)
    ]
    return GenResult(
        case=case,
        answer=answer,
        tool_called=tool_called,
        returned_ids=returned_ids,
        returned_prices=returned_prices,
        out_of_scope_ids=sorted(claimed_ids - returned_ids),
        out_of_scope_prices=sorted(bad_prices),
    )


def summarise(results: list[GenResult]) -> dict[str, float]:
    """汇总成三个比率。分母为 0 时返回 0.0，绝不抛异常（与 metrics.py 的约定一致）。"""
    if not results:
        return {"id_ok_rate": 0.0, "price_ok_rate": 0.0, "tool_ok_rate": 0.0}

    n = len(results)
    return {
        "id_ok_rate": sum(1 for r in results if r.id_ok) / n,
        "price_ok_rate": sum(1 for r in results if r.price_ok) / n,
        "tool_ok_rate": sum(1 for r in results if r.tool_ok) / n,
    }
