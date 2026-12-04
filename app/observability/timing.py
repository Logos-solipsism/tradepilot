"""一次请求的分段耗时：只累加 (stage, ms)，收尾打一行 JSON。

**为什么不用 OpenTelemetry**：这是教学项目，opentelemetry-sdk 会带进 exporter、
采样器、上下文传播一整套依赖；而这里要回答的问题只有一个——"RAG 检索、工具调用、
LLM 生成各占多少毫秒"。time.perf_counter() 是单调时钟（不受系统时间调整影响），
微秒分辨率，足够回答这个问题，且零依赖。

**为什么不做成中间件 + ContextVar**：一次请求的耗时分散在三个地方——router（会话加载、
总耗时、索引状态）、LLM 客户端包装器、工具箱包装器。中间件拿不到"哪一段"，而隐式上下文
会让"这次计时到底挂在哪"变成只能靠运行才能确认的事。把 recorder 显式传进这三个包装器，
既没有隐藏状态，也让测试能直接断言它收到了什么。

**打点本身有多慢**：stage() 只做一次 perf_counter 差分 + 往 list 里 append 一个
小 dict，整行 JSON 也只在请求收尾时 log 一次（不写文件、不发网络、不 fsync）。
实测一个计时点约 2us（见交付说明里的基准）：一次 /chat 有 5~8 个计时点，
合计约 10~16us，相对一次几十到几百毫秒的模型调用可以忽略。
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field

log = logging.getLogger("app.timing")

# 日志里保留到 0.01ms：再精确的尾巴对排查没有信息量，只会让同一行更难读
_PRECISION = 2


def _ms(started: float, ended: float | None = None) -> float:
    return round(((ended if ended is not None else time.perf_counter()) - started) * 1000.0, _PRECISION)


class _NoSpan:
    """没有 recorder 时的空实现：直调 run_tool_loop 的代码路径不该多付任何东西。"""

    __slots__ = ()

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc) -> bool:
        return False


_NO_SPAN = _NoSpan()


class _Span:
    """同步上下文管理器：with 块里可以照常 await，计时不含额外开销。"""

    __slots__ = ("_recorder", "_name", "_extra", "_started")

    def __init__(self, recorder, name: str, extra: dict) -> None:
        self._recorder = recorder
        self._name = name
        self._extra = extra
        self._started = 0.0

    def __enter__(self) -> None:
        self._started = time.perf_counter()
        return None

    def __exit__(self, exc_type, exc, tb) -> bool:
        extra = self._extra
        if exc_type is not None:
            # 失败的那一段同样要计入总账，否则"总耗时"和"分段之和"对不上时没法解释
            extra = {**extra, "error": exc_type.__name__}
        self._recorder.stage(self._name, _ms(self._started), **extra)
        return False


@dataclass
class StageRecorder:
    """一次请求的分段计时器。

    同名 stage 会自动编号（llm.complete 出现 n=1/2/3…），因为多轮工具循环里
    "第一次 LLM 调用"和"第三次"的耗时是两件事，合并成一个平均数就没有诊断价值了。
    """

    trace_id: str
    route: str
    started: float = field(default_factory=time.perf_counter)
    stages: list = field(default_factory=list)
    _seq: dict = field(default_factory=dict, repr=False)

    def stage(self, name: str, ms: float, **extra) -> None:
        self._seq[name] = self._seq.get(name, 0) + 1
        entry = {"stage": name, "ms": round(float(ms), _PRECISION), "n": self._seq[name]}
        entry.update(extra)
        self.stages.append(entry)

    def span(self, name: str, **extra):
        return _Span(self, name, extra)

    def stage_since(self, name: str, started: float, **extra) -> None:
        """收一段"自己拿 started 起算"的计时：生成器/包装器没法用 with 时走这条。"""
        self.stage(name, _ms(started), **extra)

    def elapsed_ms(self) -> float:
        return _ms(self.started)

    def emit(self, **extra) -> dict:
        """打一行 JSON 并返回同一份内容——测试直接断言返回值，不必去解析日志。"""
        record = {
            "trace_id": self.trace_id,
            "route": self.route,
            "total_ms": self.elapsed_ms(),
            "stages": self.stages,
        }
        record.update(extra)
        # separators 去掉空格：一行更短，按行扫日志时也不会被空白骗到
        log.info(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
        return record


def span(recorder, name: str, **extra):
    """没有 recorder 时返回空实现：不传 recorder 的既有调用路径（含单测直调）零成本。"""
    return _NO_SPAN if recorder is None else recorder.span(name, **extra)

