"""进程配置：来自环境变量（不足时回落到仓库根目录的 .env），进程启动后不再变化。"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from functools import lru_cache

from app.env_file import apply_env_file

log = logging.getLogger(__name__)

VERSION = "0.1.0"

_DEFAULT_BASE_URL = "https://api.siliconflow.cn/v1"
_DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
_DEFAULT_AGENT_BASE_URL = "http://127.0.0.1:18090"
# bge-m3 在 SiliconFlow 上免费、1024 维；与哈希降级向量的维度保持一致，
# 这样"有没有 key"不会把下游 faiss 索引的维度换掉（换了就必须重建整个索引）
_DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"
_DEFAULT_EMBEDDING_DIMENSION = 1024


def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name)
    return default if raw is None or not raw.strip() else raw.strip()


def _env_number(name: str, default, cast):
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return cast(raw.strip())
    except ValueError as exc:
        raise ValueError(f"环境变量 {name} 不是合法数值: {raw!r}") from exc


# httpx 0.28 解析 NO_PROXY 时会把 "[::1]" 读成 host 为空、port 为 ":1]"，
# 于是 **连 httpx.Client() 都构造不出来**（InvalidURL: Invalid port ':1]'），
# 不是请求失败而是客户端造不出来——四个上游调用点会一起挂。
# 而 Node/undici 生态正好相反：它认 "[::1]"、不认裸 "::1"，所以不少工具
# （含 DSH 本身）会把两种写法一起写进 NO_PROXY，两边规则撞车。
# 这里剔掉带方括号的 IPv6 项：回环绕过能力一点没损失（localhost / 127.0.0.1 /
# 裸 ::1 都还在），只是去掉 httpx 认不出的那种写法。
def _sanitize_no_proxy() -> list[str]:
    """把 NO_PROXY / no_proxy 里带方括号的项剔掉，返回被剔掉的项（用于日志）。

    同时写大小写两个名字：httpx 走 urllib 的 getproxies，它两个都会读。
    """
    removed: list[str] = []
    for name in ("NO_PROXY", "no_proxy"):
        raw = os.environ.get(name)
        if raw is None:
            continue
        parts = [item.strip() for item in raw.split(",") if item.strip()]
        kept = [item for item in parts if not item.startswith("[")]
        dropped = [item for item in parts if item.startswith("[")]
        if not dropped:
            continue
        os.environ[name] = ",".join(kept)
        removed.extend(item for item in dropped if item not in removed)
    return removed


@dataclass(frozen=True)
class Settings:
    """运行期配置快照。frozen：任何组件都别偷偷改配置。"""

    internal_secret: str = ""
    llm_base_url: str = _DEFAULT_BASE_URL
    llm_api_key: str = ""
    llm_model: str = _DEFAULT_MODEL
    llm_timeout_seconds: float = 30.0
    # 采样参数。默认 temperature=0.0（贪心解码）而不是常见示例里的 0.7：
    # 导购场景的输出是**要能复盘**的——用户拿着"昨天推荐的那双鞋"回来问，
    # 或者线上出了"推荐错商品"的投诉，都必须能把当时的结果原样重放一遍。
    # 温度一高，同样的历史 + 同样的问句会给出不同的商品列表与不同的价格口径，
    # 复盘就退化成"再跑一次看看能不能撞回来"，那等于没有复盘。
    # top_p 默认 1.0（不截断候选集）：温度已经是 0，裁剪候选集只会让"为什么是这双"
    # 更难解释——第一顺位被 top_p 砍掉时，模型输出会变得难以归因。
    # 想放开多样性（比如做多样推荐）再调高这两个值：取值范围在下面 __post_init__ 里校验，
    # 越界在构造期就炸，绝不透传给上游让它回一个 400 再来猜。
    llm_temperature: float = 0.0
    llm_top_p: float = 1.0
    # 有界重试：总尝试次数（1 = 不重试）。默认 3 的理由是 429/5xx/超时多为偶发，
    # 一次就放弃会把偶发抖动直接暴露成 /chat 的 502；但不设上限又会放大上游故障，
    # 所以次数与退避都走配置、且在构造期校验，绝不无限重试。
    llm_max_attempts: int = 3
    llm_retry_backoff_seconds: float = 0.2
    session_backend: str = "memory"
    session_window: int = 20
    session_ttl_days: int = 7
    redis_url: str = "redis://127.0.0.1:6379/0"
    # 商品目录上游（Java 侧 trademall 的 agent 服务）；token 为空时本地服务仍能起，
    # 但 CatalogClient 会 fail-closed 直接报上游错误，绝不假装"没有商品"
    agent_service_base_url: str = _DEFAULT_AGENT_BASE_URL
    agent_service_token: str = ""
    catalog_cache_ttl_seconds: int = 300
    # 向量召回第三路。embedding_api_key 留空 = 走确定性哈希降级（离线/未配 key 时也能跑），
    # 绝不假装调过模型；base_url 复用 llm_base_url 的默认值但不复用 llm_api_key：
    # 生成模型和 embedding 是两个独立计费项，切换其中一个不该顺带切换另一个
    embedding_base_url: str = _DEFAULT_BASE_URL
    embedding_api_key: str = ""
    embedding_model: str = _DEFAULT_EMBEDDING_MODEL
    embedding_dimension: int = _DEFAULT_EMBEDDING_DIMENSION
    embedding_timeout_seconds: float = 30.0
    version: str = VERSION

    def __post_init__(self) -> None:
        if self.session_backend not in ("memory", "redis"):
            raise ValueError(
                f"SESSION_BACKEND 只支持 memory|redis，收到 {self.session_backend!r}"
            )
        if self.session_window < 1:
            raise ValueError("SESSION_WINDOW 必须 >= 1")
        if self.session_ttl_days < 1:
            raise ValueError("SESSION_TTL_DAYS 必须 >= 1")
        if self.embedding_dimension < 1:
            raise ValueError("EMBEDDING_DIMENSION 必须 >= 1")
        # 启动时拒绝无效的超时预算，避免把配置错误拖到上游请求时才暴露。
        for name, timeout in (
            ("LLM_TIMEOUT_SECONDS", self.llm_timeout_seconds),
            ("EMBEDDING_TIMEOUT_SECONDS", self.embedding_timeout_seconds),
        ):
            if not math.isfinite(timeout) or timeout <= 0:
                raise ValueError(f"{name} 必须是有限正数，收到 {timeout!r}")
        # 采样参数按上游（OpenAI 兼容协议）的定义校验，越界在这里就炸：
        # 透传给上游的后果是每次请求都 400，排查时还看不到"是哪个值不合法"
        if not 0.0 <= self.llm_temperature <= 2.0:
            raise ValueError(f"LLM_TEMPERATURE 必须在 0~2 之间，收到 {self.llm_temperature!r}")
        if not 0.0 <= self.llm_top_p <= 1.0:
            raise ValueError(f"LLM_TOP_P 必须在 0~1 之间，收到 {self.llm_top_p!r}")
        if self.llm_max_attempts < 1:
            raise ValueError(
                f"LLM_MAX_ATTEMPTS 必须 >= 1（1 表示不重试），收到 {self.llm_max_attempts!r}"
            )
        if self.llm_retry_backoff_seconds < 0:
            raise ValueError(
                "LLM_RETRY_BACKOFF_SECONDS 必须 >= 0，"
                f"收到 {self.llm_retry_backoff_seconds!r}"
            )

    @property
    def llm_is_fake(self) -> bool:
        """没有 API key 就只能是占位模式——绝不假装调过模型。"""
        return not self.llm_api_key.strip()

    @property
    def chat_completions_url(self) -> str:
        return self.llm_base_url.rstrip("/") + "/chat/completions"

    @property
    def catalog_products_url(self) -> str:
        return self.agent_service_base_url.rstrip("/") + "/api/agent/products"

    @property
    def embedding_is_fake(self) -> bool:
        """没有 embedding key 就只能用哈希向量——绝不假装调过真模型。"""
        return not self.embedding_api_key.strip()

    @property
    def embeddings_url(self) -> str:
        return self.embedding_base_url.rstrip("/") + "/embeddings"


def load_settings() -> Settings:
    # 先加载 .env 再读环境变量：apply_env_file 只填**尚未存在**的键，
    # 因此真实环境变量仍然优先，.env 只是"本机便利默认值"。
    # 不在这里抛任何错：文件不存在、格式错、编码不对都只是不加载。
    apply_env_file()
    # 再修 NO_PROXY：它可能来自 .env、也可能来自宿主进程（Node 生态常写 [::1]）。
    # 必须赶在**任何 httpx 客户端被构造之前**——构造阶段就会解析它。
    dropped = _sanitize_no_proxy()
    if dropped:
        log.info("已从 NO_PROXY 移除 httpx 无法解析的项 %s", dropped)
    return Settings(
        internal_secret=_env_str("INTERNAL_SECRET", ""),
        llm_base_url=_env_str("LLM_BASE_URL", _DEFAULT_BASE_URL),
        llm_api_key=_env_str("LLM_API_KEY", ""),
        llm_model=_env_str("LLM_MODEL", _DEFAULT_MODEL),
        llm_timeout_seconds=_env_number("LLM_TIMEOUT_SECONDS", 30.0, float),
        llm_temperature=_env_number("LLM_TEMPERATURE", 0.0, float),
        llm_top_p=_env_number("LLM_TOP_P", 1.0, float),
        llm_max_attempts=_env_number("LLM_MAX_ATTEMPTS", 3, int),
        llm_retry_backoff_seconds=_env_number("LLM_RETRY_BACKOFF_SECONDS", 0.2, float),
        session_backend=_env_str("SESSION_BACKEND", "memory").lower(),
        session_window=_env_number("SESSION_WINDOW", 20, int),
        session_ttl_days=_env_number("SESSION_TTL_DAYS", 7, int),
        redis_url=_env_str("REDIS_URL", "redis://127.0.0.1:6379/0"),
        agent_service_base_url=_env_str("AGENT_SERVICE_BASE_URL", _DEFAULT_AGENT_BASE_URL),
        # 空 token 不在 __post_init__ 里抛错：本地没配 token 服务也要能起，
        # fail-closed 的判断放在 CatalogClient 里（真正要发请求的那一刻）
        agent_service_token=_env_str("AGENT_SERVICE_TOKEN", ""),
        catalog_cache_ttl_seconds=_env_number("CATALOG_CACHE_TTL_SECONDS", 300, int),
        embedding_base_url=_env_str("EMBEDDING_BASE_URL", _DEFAULT_BASE_URL),
        embedding_api_key=_env_str("EMBEDDING_API_KEY", ""),
        embedding_model=_env_str("EMBEDDING_MODEL", _DEFAULT_EMBEDDING_MODEL),
        embedding_dimension=_env_number(
            "EMBEDDING_DIMENSION", _DEFAULT_EMBEDDING_DIMENSION, int
        ),
        embedding_timeout_seconds=_env_number("EMBEDDING_TIMEOUT_SECONDS", 30.0, float),
        version=VERSION,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """带缓存：环境变量只在首次读取时生效，避免同一个进程里配置漂移。"""
    return load_settings()
