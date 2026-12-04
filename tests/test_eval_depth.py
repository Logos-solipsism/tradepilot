"""离线评估的 --depth 通路：默认不变、能透传到检索、报告里能看出跑的是哪一档。"""

from __future__ import annotations

from app.eval.fixture_catalog import build_fixture_catalog
from app.eval.labels import QUERIES
from app.eval.run_eval import _parse_args, evaluate, format_report, summarise
from app.retrieval.bm25 import BM25Index, RRF_DEPTH_DEFAULT


def _index() -> BM25Index:
    return BM25Index(build_fixture_catalog())


def test_depth_defaults_to_the_same_constant_as_the_retrieval_layer():
    """CLI 默认值必须与检索层同源：抄一个字面量 10 进来，日后两处漂移没人发现。"""
    assert _parse_args([]).depth == RRF_DEPTH_DEFAULT == 10
    assert _parse_args(["--mode", "fused", "--depth", "50"]).depth == 50
    # 非法输入交给 argparse 报错，不用我们自己维护一套校验
    import pytest

    with pytest.raises(SystemExit):
        _parse_args(["--depth", "abc"])


def test_evaluate_ignores_depth_for_the_single_route_mode():
    """bm25 没有 RRF、也就没有名次深度：传任何 depth 都该逐项相同，而不是报错。"""
    index = _index()
    baseline = evaluate(index, QUERIES[:10], top_k=10, mode="bm25")
    for depth in (0, 3, 50):
        assert evaluate(index, QUERIES[:10], top_k=10, mode="bm25", depth=depth) == baseline


def test_evaluate_passes_depth_down_to_the_fused_route():
    """depth 真的被透传了：开深后至少有若干 query 的名次发生变化（否则参数是空转）。"""
    index = _index()
    shallow = evaluate(index, QUERIES, top_k=10, mode="fused", depth=RRF_DEPTH_DEFAULT)
    deep = evaluate(index, QUERIES, top_k=10, mode="fused", depth=50)
    changed = [a for a, b in zip(shallow, deep) if a.ranked_ids != b.ranked_ids]
    assert changed, "depth=50 与 depth=10 的结果完全一样，说明 depth 没有被透传"
    # 默认调用与显式传默认值是同一跑
    assert evaluate(index, QUERIES, top_k=10, mode="fused") == shallow


def test_evaluate_passes_depth_down_to_the_three_route_mode():
    from app.retrieval.embedding import HashingEmbedder
    from app.retrieval.vector import VectorIndex

    docs = build_fixture_catalog()
    index = BM25Index(docs)
    vectors = VectorIndex(docs, HashingEmbedder(1024))
    shallow = evaluate(index, QUERIES[:20], top_k=10, mode="fused3", vectors=vectors, depth=10)
    deep = evaluate(index, QUERIES[:20], top_k=10, mode="fused3", vectors=vectors, depth=50)
    assert any(a.ranked_ids != b.ranked_ids for a, b in zip(shallow, deep))


def test_report_header_and_summary_line_both_show_depth():
    """两份报告并排贴进 PR 时，必须一眼看出各是哪一档 depth。"""
    index = _index()
    results = evaluate(index, QUERIES[:5], top_k=10, mode="fused", depth=50)
    lines = format_report(results, summarise(results), top_k=10, n_docs=index.n_docs, mode="fused", depth=50)
    header = lines[1]
    assert "depth=50" in header
    # 与现有的 `mode | split | ...` 风格一致：depth 夹在 mode 与 split 之间
    summary = lines[-1]
    assert summary.startswith("fused | depth=50 | ")


def test_report_says_depth_is_not_applicable_for_the_single_route_mode():
    """bm25 单路没有名次深度，报告里写 n/a，而不是照抄一个它没参与的数字。"""
    index = _index()
    results = evaluate(index, QUERIES[:5], top_k=10, mode="bm25")
    lines = format_report(results, summarise(results), top_k=10, n_docs=index.n_docs, mode="bm25")
    assert "depth=n/a" in lines[1]
    assert lines[-1].startswith("bm25 | depth=n/a | ")


def test_report_default_depth_is_ten_when_not_passed():
    index = _index()
    results = evaluate(index, QUERIES[:5], top_k=10, mode="fused")
    lines = format_report(results, summarise(results), top_k=10, n_docs=index.n_docs, mode="fused")
    assert "depth=10" in lines[1]
    assert "| 150 条固定商品" in lines[1]
