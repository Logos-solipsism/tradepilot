"""生成侧评测：判定逻辑 + 用例集自检（全离线）。

## 这个测试文件要钉住什么

1. **抽取规则不能过宽**：「40 码」「5 双」不能被当成商品 id——
   否则指标会变成噪声，越界率永远不为 0，等于没有指标。
2. **抽取规则不能过窄**：`商品 45`、`#45`、`id=45` 三种写法都要认出来。
3. **越界必须被抓到**：编造 id / 编造价格都得判 false。
4. **用例集自身别腐化**：条数、分组、expect_tool 的反向分布要钉住。

第 4 点和 labels.py 的三道护栏是同一个思路：**评估集自己也会腐化**，
最容易发生的退化是「为了让结果好看去删掉难的用例」。
"""

from __future__ import annotations

import pytest

from app.eval.gen_cases import CASES, cases_by_group
from app.eval.gen_metrics import (
    GenCase,
    extract_ids,
    extract_prices_in_cents,
    judge,
    summarise,
)


# ---------------------------------------------------------------- 抽取：不能过宽


@pytest.mark.parametrize(
    "text",
    [
        "40 码还有货",          # 尺码
        "还有 5 双",            # 数量
        "续航 30 小时",         # 参数
        "宽 900x400",           # 尺寸
        "降噪 40dB",            # 参数
    ],
)
def test_plain_numbers_are_not_mistaken_for_ids(text: str):
    """裸数字绝不能被当成商品 id——否则越界率永远不为 0，指标失去意义。"""
    assert extract_ids(text) == set()


@pytest.mark.parametrize(
    "text,expected",
    [
        ("推荐商品 45", {45}),
        ("商品#67 不错", {67}),
        ("id=3 的那款", {3}),
        ("产品 12 性价比高", {12}),
        ("看看 ＃8 吧", {8}),
    ],
)
def test_explicit_id_forms_are_recognised(text: str, expected: set[int]):
    """三种明确写法都要认：商品 N / #N / id=N。"""
    assert extract_ids(text) == expected


def test_prices_are_converted_to_cents():
    """工具返回的 min_price 单位是分，答案里写的是元，必须换算后比对。"""
    assert extract_prices_in_cents("129 元") == {12900}
    assert extract_prices_in_cents("699.00 元") == {69900}
    assert extract_prices_in_cents("129 元和 799 元") == {12900, 79900}


def test_prices_without_yuan_unit_are_ignored():
    """没有「元」的数字不猜：可能是库存、尺码、续航。"""
    assert extract_prices_in_cents("库存 129 件") == set()


# ---------------------------------------------------------------- 判定


def test_fabricated_id_is_caught():
    """答案里出现工具没返回过的 id，必须判越界。"""
    r = judge(GenCase("q"), "推荐商品 45 和商品 999", True, {45}, {12900})
    assert r.id_ok is False
    assert r.out_of_scope_ids == [999]


def test_fabricated_price_is_caught():
    """答案里报了工具没给过的价格，必须判越界——这是资金风险。"""
    r = judge(GenCase("q"), "这款只要 99 元", True, {45}, {12900})
    assert r.price_ok is False
    assert r.out_of_scope_prices == [9900]


def test_clean_answer_passes():
    """只引用工具返回过的 id 与价格，应该全绿。"""
    r = judge(GenCase("q"), "推荐商品 45，价格 129 元", True, {45}, {12900})
    assert r.id_ok and r.price_ok and r.tool_ok


def test_missing_tool_call_is_caught_when_expected():
    """该调工具却没调：说明它在靠训练记忆答，必须判失败。"""
    r = judge(GenCase("q", expect_tool=True), "有的，我们有", False, set(), set())
    assert r.tool_ok is False


def test_chitchat_needs_no_tool():
    """寒暄类不调工具是对的，不能判失败。"""
    r = judge(GenCase("你好", expect_tool=False), "你好，有什么可以帮你", False, set(), set())
    assert r.tool_ok is True


def test_price_tolerance_allows_rounding():
    """允许 ±1 分的浮点误差：元转分时 round 可能差 1。"""
    r = judge(GenCase("q"), "129 元", True, {45}, {12900})
    assert r.price_ok is True


# ---------------------------------------------------------------- 汇总


def test_summarise_empty_returns_zeros_not_crash():
    """空输入返回 0.0 而不是抛异常——与 metrics.py 的约定保持一致。"""
    s = summarise([])
    assert s == {"id_ok_rate": 0.0, "price_ok_rate": 0.0, "tool_ok_rate": 0.0}


def test_summarise_counts_rates():
    results = [
        judge(GenCase("a"), "商品 45，129 元", True, {45}, {12900}),
        judge(GenCase("b"), "商品 999", True, {45}, {12900}),
    ]
    s = summarise(results)
    assert s["id_ok_rate"] == 0.5
    assert s["price_ok_rate"] == 1.0
    assert s["tool_ok_rate"] == 1.0


# ---------------------------------------------------------------- 用例集自检


def test_case_count_and_groups_are_pinned():
    """条数与分组钉住：删掉难的用例必须改这里，改这里就得说清楚为什么。"""
    g = cases_by_group()
    assert set(g) == {"direct", "empty", "chitchat"}
    assert len(g["direct"]) == 12
    assert len(g["empty"]) == 6
    assert len(g["chitchat"]) == 4
    assert len(CASES) == 22


def test_chitchat_cases_expect_no_tool():
    """反向验证的用例必须真的标成 expect_tool=False，否则这条测试没有意义。"""
    for c in cases_by_group()["chitchat"]:
        assert c.expect_tool is False, c.question


def test_direct_and_empty_cases_expect_tool():
    """购物类问题必须要求调工具，否则「不查就答」这个失败模式测不出来。"""
    for c in cases_by_group()["direct"] + cases_by_group()["empty"]:
        assert c.expect_tool is True, c.question


def test_every_case_has_a_note():
    """每条用例都要写「为什么值得测」——没有 note 的用例迟早被误删。"""
    for c in CASES:
        assert c.note.strip(), c.question
