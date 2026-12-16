"""生成侧评测入口：离线 fixture 工具箱 + usage 汇总 + 退出码语义（全离线）。"""

from __future__ import annotations

import asyncio
import json

import pytest

from app.eval.fixture_toolbox import FixtureToolbox
from app.eval.gen_cases import CASES
from app.eval.gen_metrics import GenResult
from app.eval import run_gen_eval
from app.llm.client import LlmResult, LlmUsage, ToolCall


class _StubLlm:
    """模拟"先调 search_products，再基于工具结果回答"的模型。"""

    is_fake = False

    def __init__(self) -> None:
        self.complete_calls = 0

    async def complete(self, messages, tools=None):
        self.complete_calls += 1
        has_tool_result = any(m.get("role") == "tool" for m in messages)
        if not has_tool_result:
            question = next(m["content"] for m in reversed(messages) if m["role"] == "user")
            return LlmResult(
                content="",
                usage=LlmUsage(input=10, output=5, total=15),
                tool_calls=[
                    ToolCall(
                        id="call-1",
                        name="search_products",
                        arguments=json.dumps({"query": question, "top_k": 3}, ensure_ascii=False),
                    )
                ],
            )
        return LlmResult(
            content="",
            usage=LlmUsage(input=10, output=5, total=15),
        )

    async def complete_stream(self, messages, tools=None):
        payload = next(
            (json.loads(m["content"]) for m in reversed(messages) if m.get("role") == "tool"),
            None,
        )
        items = (payload or {}).get("items") or []
        if not items:
            yield "没有找到相关商品。"
            return
        first = items[0]
        yield f"推荐商品 {first['id']}，"
        yield f"价格 {first['min_price'] / 100:.2f} 元。"

    async def stream_round(self, messages, tools=None):
        from app.llm.client import LlmStreamChunk

        has_tool_result = any(m.get("role") == "tool" for m in messages)
        if not has_tool_result:
            question = next(m["content"] for m in reversed(messages) if m["role"] == "user")
            yield LlmStreamChunk(
                result=LlmResult(
                    content="",
                    usage=LlmUsage(input=10, output=5, total=15),
                    tool_calls=[
                        ToolCall(
                            id="call-1",
                            name="search_products",
                            arguments=json.dumps(
                                {"query": question, "top_k": 3}, ensure_ascii=False
                            ),
                        )
                    ],
                )
            )
            return
        payload = next(
            (json.loads(m["content"]) for m in reversed(messages) if m.get("role") == "tool"),
            None,
        )
        items = (payload or {}).get("items") or []
        text = "没有找到相关商品。"
        if items:
            first = items[0]
            text = f"推荐商品 {first['id']}，价格 {first['min_price'] / 100:.2f} 元。"
        yield LlmStreamChunk(text=text)
        yield LlmStreamChunk(
            result=LlmResult(content=text, usage=LlmUsage(input=10, output=5, total=15))
        )


def test_fixture_toolbox_search_detail_and_invalid_args():
    box = FixtureToolbox()

    text, ok = asyncio.run(box.invoke("search_products", json.dumps({"query": "跑步鞋"}, ensure_ascii=False)))
    assert ok is True
    data = json.loads(text)
    assert data["count"] == len(data["items"]) > 0
    assert set(data["items"][0]) == {"id", "title", "min_price", "sku_count"}

    text, ok = asyncio.run(box.invoke("get_product_detail", json.dumps({"product_id": 1})))
    assert ok is True
    detail = json.loads(text)
    assert detail["id"] == 1
    assert set(detail) == {"id", "title", "description", "min_price", "skus"}

    text, ok = asyncio.run(box.invoke("search_products", "{bad json"))
    assert ok is False and "error" in json.loads(text)

    text, ok = asyncio.run(box.invoke("search_products", json.dumps({"query": "", "top_k": 3})))
    assert ok is False

    text, ok = asyncio.run(box.invoke("no_such_tool", "{}"))
    assert ok is False


def test_fixture_toolbox_runs_all_22_cases_with_stub_llm():
    outcomes = asyncio.run(run_gen_eval._run_all(CASES, _StubLlm(), FixtureToolbox()))
    assert len(outcomes) == 22
    for o in outcomes:
        r = o.result
        assert r.id_ok, r.case.question
        assert r.price_ok, r.case.question
        assert r.tool_ok, r.case.question
        assert len(o.stats.traces) == 1
        assert o.stats.traces[0].name == "search_products"


def test_usage_summary_totals_and_averages():
    outcomes = asyncio.run(run_gen_eval._run_all(CASES, _StubLlm(), FixtureToolbox()))
    lines = "\n".join(run_gen_eval.format_usage_summary(outcomes))
    # 每条用例：complete 调两次，每次 10/5/15 → 20/10/30；22 条 → 440/220/660
    assert "input tokens=440" in lines
    assert "output tokens=220" in lines
    assert "total tokens=660" in lines
    assert "每用例均值：input=20.0  output=10.0  total=30.0" in lines
    assert "工具调用次数=22" in lines
    assert "每用例均值=1.00" in lines
    assert "总耗时=" in lines


def test_group_report_empty_group_shows_dash_not_zero():
    outcomes = asyncio.run(run_gen_eval._run_all(CASES[:2], _StubLlm(), FixtureToolbox()))
    lines = "\n".join(run_gen_eval.format_group_report([o.result for o in outcomes]))
    # 只跑了 direct 前两条：其余两个分组 n=0，必须是 — 而不是 0.000
    for name in ("empty", "chitchat"):
        line = next(l for l in lines.splitlines() if name in l)
        assert "n= 0" in line
        assert "0.000" not in line
        assert "—" in line
    direct = next(l for l in lines.splitlines() if "direct" in l)
    assert "id 守界率=1.000" in direct


def test_main_returns_zero_when_all_cases_pass(monkeypatch):
    monkeypatch.setattr(run_gen_eval, "LlmClient", lambda settings: _StubLlm())
    seen: list[str] = []
    monkeypatch.setattr("builtins.print", lambda *a, **k: seen.append(" ".join(str(x) for x in a)))

    assert run_gen_eval.main([]) == 0
    report = "\n".join(seen)
    assert "usage 汇总" in report
    assert "分组三率" in report
    assert "失败明细" in report


def test_main_returns_one_when_cases_fail(monkeypatch):
    class _BrokenLlm:
        is_fake = False

        async def complete(self, messages, tools=None):
            return LlmResult(content="商品 999，价格 1.00 元")

        async def stream_round(self, messages, tools=None):
            from app.llm.client import LlmStreamChunk

            yield LlmStreamChunk(text="商品 999，价格 1.00 元")
            yield LlmStreamChunk(
                result=LlmResult(
                    content="商品 999，价格 1.00 元", usage=LlmUsage(input=1, output=1, total=2)
                )
            )

    monkeypatch.setattr(run_gen_eval, "LlmClient", lambda settings: _BrokenLlm())
    monkeypatch.setattr("builtins.print", lambda *a, **k: None)

    assert run_gen_eval.main([]) == 1


def test_main_fake_mode_reports_normally_without_crashing(capsys):
    code = run_gen_eval.main(["--fake", "--limit", "2"])
    out = capsys.readouterr().out
    assert code == 1  # 两条 direct 用例在 fake 下没调工具，正常报失败而不是炸
    assert "fake" in out
    assert "usage 汇总" in out
    assert len([l for l in out.splitlines() if l.startswith("Q: ")]) == 2


def test_limit_only_runs_prefix(monkeypatch):
    monkeypatch.setattr(run_gen_eval, "LlmClient", lambda settings: _StubLlm())
    monkeypatch.setattr("builtins.print", lambda *a, **k: None)
    cases_seen: list[str] = []
    original = run_gen_eval.run_one_with_stats

    async def spy(case, llm, toolbox):
        cases_seen.append(case.question)
        return await original(case, llm, toolbox)

    monkeypatch.setattr(run_gen_eval, "run_one_with_stats", spy)
    assert run_gen_eval.main(["--limit", "3"]) == 0
    assert cases_seen == [c.question for c in CASES[:3]]
