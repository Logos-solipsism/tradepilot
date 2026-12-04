"""生成侧评测的运行器：跑一遍用例集，出三条比率。

用法：`python -m app.eval.run_gen_eval`

它做的事：对每条用例跑一次 `stream_final_answer`（或 `run_tool_loop`），
收集**工具实际返回了什么**（id 与价格），再判答案有没有越界。

关键点：判据需要「工具返回集合」，所以要**在工具层拦截**，不能只看最终答案——
只看答案的话，一个编造的 id 和一个真实存在的 id 长得一模一样。
"""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import dataclass, field

from app.eval.fixture_catalog import build_fixture_catalog
from app.eval.gen_cases import CASES, cases_by_group
from app.eval.gen_metrics import GenCase, GenResult, judge, summarise


@dataclass
class ToolHarvest:
    """记录一次评测里工具实际返回过的 id 与价格。"""

    ids: set[int] = field(default_factory=set)
    prices: set[int] = field(default_factory=set)
    called: bool = False

    def absorb(self, payload: str) -> None:
        """从工具返回的 JSON 文本里抽 id 与价格。"""
        try:
            data = json.loads(payload)
        except (TypeError, ValueError):
            return
        if not isinstance(data, dict):
            return
        for item in data.get("items") or []:
            if isinstance(item, dict):
                self.ids.add(int(item["id"])) if isinstance(item.get("id"), int) else None
                price = item.get("min_price")
                if isinstance(price, int):
                    self.prices.add(price)
        # get_product_detail 的形状不同：id + skus[].price
        if isinstance(data.get("id"), int):
            self.ids.add(data["id"])
        for sku in data.get("skus") or []:
            if isinstance(sku, dict) and isinstance(sku.get("price"), int):
                self.prices.add(sku["price"])
        min_price = data.get("min_price")
        if isinstance(min_price, int):
            self.prices.add(min_price)


async def run_one(case: GenCase, llm, toolbox) -> GenResult:
    """跑一条用例并判定。

    这里**不启动完整的 Agent 循环**，而是走与生产同一条工具链路（`toolbox.invoke`），
    因为要判的是「答案与工具返回是否一致」，而不是「模型会不会用工具」。
    模型调用用 fake 或注入的 stub，评测本身不联网。
    """
    harvest = ToolHarvest()
    answer = ""
    async for chunk in _produce(case, llm, toolbox, harvest):
        answer += chunk
    return judge(
        case=case,
        answer=answer,
        tool_called=harvest.called,
        returned_ids=harvest.ids,
        returned_prices=harvest.prices,
    )


async def _produce(case: GenCase, llm, toolbox, harvest: ToolHarvest):
    """把「模型 + 工具」跑一遍，边跑边把工具返回收进 harvest。"""
    from app.agent.loop import stream_final_answer

    # 用一个包装过的 toolbox：invoke 时抄一份返回内容到 harvest。
    class _Hooked:
        def __init__(self, inner, h):
            self._inner = inner
            self._h = h

        async def invoke(self, name, arguments):
            self._h.called = True
            text, ok = await self._inner.invoke(name, arguments)
            self._h.absorb(text)
            return text, ok

    hooked = _Hooked(toolbox, harvest)
    async for chunk in stream_final_answer(llm, hooked, [], case.question):
        yield chunk


def format_report(results: list[GenResult]) -> list[str]:
    """把结果排成可粘贴的报告。"""
    lines: list[str] = []
    lines.append("=" * 78)
    lines.append(f"Tradepilot 生成侧评测 | {len(results)} 条用例 | 判据：id/价格是否越界")
    lines.append("=" * 78)

    overall = summarise(results)
    lines.append(f"overall  id 守界率={overall['id_ok_rate']:.3f}  价格守界率={overall['price_ok_rate']:.3f}  工具使用率={overall['tool_ok_rate']:.3f}")
    lines.append("")

    # 越界明细：只列失败的，方便一眼看到问题
    bad = [r for r in results if not (r.id_ok and r.price_ok and r.tool_ok)]
    lines.append(f"越界用例：{len(bad)} / {len(results)}")
    for r in bad:
        reasons = []
        if r.out_of_scope_ids:
            reasons.append(f"编造 id {r.out_of_scope_ids}")
        if r.out_of_scope_prices:
            reasons.append(f"编造价格(分) {r.out_of_scope_prices}")
        if not r.tool_ok:
            reasons.append("该调工具却没调")
        lines.append(f"  ✗ {r.case.question[:24]:26s} -> {'; '.join(reasons)}")
    return lines


def main(argv: list[str] | None = None) -> int:
    # 延迟导入：只有真跑评测时才需要 LangGraph 与 toolbox
    from app.api.deps import get_catalog_index, get_toolbox  # noqa: F401

    print("这个 runner 需要注入 llm 与 toolbox；离线单测见 tests/test_gen_eval.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
