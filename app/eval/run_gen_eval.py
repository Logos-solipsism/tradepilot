"""生成侧评测的运行器：跑一遍用例集，出三条比率。

用法：`python -m app.eval.run_gen_eval [--fake] [--limit N]`

它做的事：对每条用例跑一次 `stream_final_answer`，收集**工具实际返回了什么**
（id 与价格）与本次的 usage / traces，再判答案有没有越界。

关键点：判据需要「工具返回集合」，所以要**在工具层拦截**，不能只看最终答案——
只看答案的话，一个编造的 id 和一个真实存在的 id 长得一模一样。

默认走 `load_settings()` 的真实 LlmClient（.env 里有 key 就是真模型），
商品目录用离线 fixture 的 150 条 ProductDoc，不依赖 Java 服务；
`--fake` 走 fake 模式做冒烟（只验证报告/退出码链路，不代表任何质量结论）。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import dataclass, field

from app.eval.fixture_catalog import build_fixture_catalog
from app.eval.fixture_toolbox import FixtureToolbox
from app.eval.gen_cases import CASES, cases_by_group
from app.eval.gen_metrics import GenCase, GenResult, judge, summarise
from app.llm.client import LlmClient, LlmUsage
from app.agent.loop import ToolTrace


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


@dataclass
class RunStats:
    """单条用例的运行观测（与判定结果分开：判的是护栏，观测量是成本与耗时）。"""

    usage: LlmUsage = LlmUsage()
    traces: list[ToolTrace] = field(default_factory=list)
    elapsed_seconds: float = 0.0


@dataclass
class EvalOutcome:
    result: GenResult
    stats: RunStats


def _plus(total: LlmUsage, extra: LlmUsage) -> LlmUsage:
    return LlmUsage(
        input=total.input + extra.input,
        output=total.output + extra.output,
        total=total.total + extra.total,
    )


async def run_one(case: GenCase, llm, toolbox) -> GenResult:
    """跑一条用例并判定。"""
    outcome = await run_one_with_stats(case, llm, toolbox)
    return outcome.result


async def run_one_with_stats(case: GenCase, llm, toolbox) -> EvalOutcome:
    """跑一条用例，判定并收上 usage / traces / 耗时。"""
    harvest = ToolHarvest()
    sink: dict = {}
    started = time.perf_counter()
    answer = ""
    async for chunk in _produce(case, llm, toolbox, harvest, sink):
        answer += chunk
    elapsed = time.perf_counter() - started
    result = judge(
        case=case,
        answer=answer,
        tool_called=harvest.called,
        returned_ids=harvest.ids,
        returned_prices=harvest.prices,
    )
    usage = sink.get("usage") or LlmUsage()
    traces = list(sink.get("traces") or [])
    return EvalOutcome(
        result=result,
        stats=RunStats(usage=usage, traces=traces, elapsed_seconds=elapsed),
    )


async def _produce(case: GenCase, llm, toolbox, harvest: ToolHarvest, sink: dict):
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
    async for chunk in stream_final_answer(llm, hooked, [], case.question, sink=sink):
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


def format_usage_summary(outcomes: list[EvalOutcome]) -> list[str]:
    """usage / 工具调用 / 耗时汇总，与逐条判定分开打。"""
    total = LlmUsage()
    tool_calls = 0
    elapsed = 0.0
    for o in outcomes:
        total = _plus(total, o.stats.usage)
        tool_calls += len(o.stats.traces)
        elapsed += o.stats.elapsed_seconds
    n = len(outcomes)

    def avg(x: int) -> float:
        return x / n if n else 0.0

    lines = [
        "",
        "-" * 78,
        "usage 汇总",
        f"  input tokens={total.input}  output tokens={total.output}  total tokens={total.total}",
        f"  每用例均值：input={avg(total.input):.1f}  output={avg(total.output):.1f}  total={avg(total.total):.1f}",
        f"  工具调用次数={tool_calls}  每用例均值={avg(tool_calls):.2f}",
        f"  总耗时={elapsed:.2f}s  每用例均值={elapsed / n if n else 0.0:.2f}s",
    ]
    return lines


def format_failures(outcomes: list[EvalOutcome]) -> list[str]:
    """失败用例明细：**原问题 + 原答案 + 越界项**全部保留，方便写进 README。"""
    lines = ["", "-" * 78, "失败明细（原样，不改写）"]
    bad = [
        o for o in outcomes
        if not (o.result.id_ok and o.result.price_ok and o.result.tool_ok)
    ]
    if not bad:
        lines.append("  无")
        return lines
    for o in bad:
        r = o.result
        reasons = []
        if r.out_of_scope_ids:
            reasons.append(f"编造 id {r.out_of_scope_ids}")
        if r.out_of_scope_prices:
            reasons.append(f"编造价格(分) {r.out_of_scope_prices}")
        if not r.tool_ok:
            reasons.append("该调工具却没调")
        lines.append(f"Q: {r.case.question}")
        lines.append(f"  原因: {'; '.join(reasons)}")
        lines.append(f"  工具返回 id={sorted(r.returned_ids)} 价格(分)={sorted(r.returned_prices)}")
        lines.append(f"  工具调用: " + (", ".join(
            f"{t.name}(ok={t.ok})" for t in o.stats.traces
        ) or "无"))
        answer = r.answer.replace("\n", "\n  ")
        lines.append(f"  A: {answer}")
    return lines


def format_group_report(results: list[GenResult]) -> list[str]:
    """按 direct / empty / chitchat 分组的三率。"""
    groups = cases_by_group()
    lines = ["", "-" * 78, "分组三率"]
    for name, cases in groups.items():
        subset = [r for r in results if r.case in cases]
        s = summarise(subset)
        # 空分组（如 --limit 没覆盖到）没有样本，打印 0.000 会误读为"全挂"，
        # 用 — 明示无数据；总体汇总不受影响。
        if subset:
            rates = (
                f"id 守界率={s['id_ok_rate']:.3f}  "
                f"价格守界率={s['price_ok_rate']:.3f}  "
                f"工具使用率={s['tool_ok_rate']:.3f}"
            )
        else:
            rates = "id 守界率=—  价格守界率=—  工具使用率=—"
        lines.append(f"  {name:8s} n={len(subset):2d}  {rates}")
    return lines


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tradepilot 生成侧评测（默认真实 LLM，商品目录离线）")
    parser.add_argument(
        "--fake",
        action="store_true",
        help="用 fake 模式冒烟（不发真实 LLM 请求；结果只验证链路，不代表质量）",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="只跑前 N 条用例（默认全部 22 条）",
    )
    return parser.parse_args(argv)


def _select_cases(limit: int | None) -> list[GenCase]:
    if limit is None:
        return list(CASES)
    return list(CASES[: max(0, limit)])


async def _run_all(cases: list[GenCase], llm, toolbox) -> list[EvalOutcome]:
    outcomes: list[EvalOutcome] = []
    for case in cases:
        outcomes.append(await run_one_with_stats(case, llm, toolbox))
    return outcomes


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    cases = _select_cases(args.limit)
    toolbox = FixtureToolbox(build_fixture_catalog())

    from app.config import Settings, load_settings

    if args.fake:
        # fake 模式必须显式清空 key，避免 `--fake` 意外发出真实请求
        llm: LlmClient = LlmClient(Settings(llm_api_key="", llm_max_attempts=1))
        mode_label = "fake 模式（--fake）"
    else:
        settings = load_settings()
        llm = LlmClient(settings)
        mode_label = (
            "fake（未配置 LLM_API_KEY）"
            if llm.is_fake
            else f"真实 LLM | model={settings.llm_model}"
        )

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    outcomes = asyncio.run(_run_all(cases, llm, toolbox))
    results = [o.result for o in outcomes]

    lines: list[str] = []
    lines.append(f"模式：{mode_label}")
    lines.append("")
    lines.extend(format_report(results))
    lines.extend(format_group_report(results))
    lines.extend(format_usage_summary(outcomes))
    lines.extend(format_failures(outcomes))
    print("\n".join(lines))

    bad = [r for r in results if not (r.id_ok and r.price_ok and r.tool_ok)]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
