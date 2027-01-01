"""「红藤秘弈」AI 战略大脑：零重依赖 OpenAI 兼容客户端、商店宏观构筑、未知词条编译缓存与生死局复核。

设计原则：
- 仅使用 Python 标准库 urllib.request，不新增第三方 SDK；
- 所有 AI 返回一律经过严格 JSON Schema 与游戏规则合法性校验，超时或异常立即降级回本地引擎；
- 日志与错误消息严格脱敏，绝不打印 API Key；
- 离线单元测试通过注入 transport 完全隔离网络。
"""

from __future__ import annotations

import gzip
import hashlib
import http.client
import itertools
import json
import logging
import os
import re
import ssl
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from svhp.activities.redvine.memory import RunMemoryRecord, RunMemoryStore, format_memories_for_prompt
from svhp.activities.redvine.rules import (
    HAND_TYPE_NAMES_ZH,
    HAND_TYPES_ORDER,
    HARD_UNRELIABLE_HANDS,
    SUIT_NAMES_ZH,
    SUITS,
    Card,
    InformantEffect,
    ShopOffer,
    StrategyDirective,
    TableState,
    classify_shop_offer_kind,
    effective_xmult_score,
    informant_order_priority,
    informant_role_tag,
    parse_drink_upgrade,
    parse_informant_effect,
    rank_label,
    score_hand,
    score_owned_informant,
)
from svhp.config import DATA_DIR

log = logging.getLogger("svhp")

DEFAULT_EFFECT_CACHE_PATH: Path = DATA_DIR / "activities" / "redvine_effect_cache.json"

# 常用 OpenAI 兼容服务商快捷预设：(显示名, base_url, 推荐默认模型)
AI_PROVIDER_PRESETS: tuple[tuple[str, str, str], ...] = (
    ("DeepSeek（推荐·性价比高）", "https://api.deepseek.com/v1", "deepseek-chat"),
    ("通义千问（DashScope）", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
    ("Gemini（OpenAI 兼容）", "https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.5-flash"),
    ("硅基流动（SiliconFlow）", "https://api.siliconflow.cn/v1", "deepseek-ai/DeepSeek-V3"),
    ("本地 Ollama（免费零费用）", "http://127.0.0.1:11434/v1", "qwen2.5:14b"),
    ("自定义 OpenAI 兼容接口", "", ""),
)

CHARACTER_TRAITS_ZH: dict[int, str] = {
    0: "通用(52牌,每5线索+1息,25满息)",
    1: "01红蔷薇(52牌,25满息,8关)",
    2: "02阿芙(52牌,仅3出牌单手压力大,6知情者槽需凑2-3乘算核,开局低线索,25满息)",
    3: "03劳伦(无JQK共40牌,禁买人物卡,25满息)",
    4: "04边沁(无利息!别攒25,剩出弃换钱)",
    5: "05尔阁(手牌+2,槽位-1需严选核心)",
    6: "06库拉蒂(26月+26羽双花色,易同花,禁买星/玫卡)",
}

_VALID_CONDITION_TAGS: frozenset[str] = frozenset(
    {"always", "zero_discards", "last_play", "all_four_suits", "held_rank", "held_face", "scaling", "unmodeled"}
)
_VALID_WAX_PRIORITIES: frozenset[str] = frozenset(
    {"", "suit_convert", "play_buff", "hold_buff", "destroy", "copy", "clue_double"}
)

TransportFn = Callable[[str, dict[str, str], dict[str, Any], float], tuple[int, str]]
GetTransportFn = Callable[[str, dict[str, str], float], tuple[int, str]]

# 明显非文本对话模型过滤关键词（用于 /models 列表降噪，若过滤后为空则自动回退原列表）
_NON_CHAT_MODEL_TOKENS: tuple[str, ...] = (
    "embedding",
    "embed",
    "rerank",
    "whisper",
    "tts",
    "dall-e",
    "flux",
    "sdxl",
    "imagen",
    "veo",
    "moderation",
    "transcribe",
    "speech",
    "bge-",
    "text-search",
    "text-similarity",
)

# 适合红藤商店快速 JSON 规划的高性价比快响应模型优先关键词（慢思考模型自动排后，避免超时）
_FAST_CHAT_PREFER_TOKENS: tuple[str, ...] = (
    "deepseek-chat",
    "deepseek-v3",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "flash",
    "qwen-plus",
    "qwen-turbo",
    "qwen2.5",
    "gpt-4o-mini",
    "gpt-4.1-mini",
    "gpt-4o",
    "sonnet",
    "haiku",
)
_SLOW_REASONING_TOKENS: tuple[str, ...] = (
    "reasoner",
    "-r1",
    "/r1",
    "o1-",
    "o3-",
    "thinking",
    "qwq",
)


AI_TABLE_MODES: tuple[str, ...] = ("off", "rescue", "always")
AI_REASONING_EFFORTS: tuple[str, ...] = ("none", "low", "minimal", "default")


@dataclass(frozen=True)
class AISettings:
    """红藤秘弈 AI 战略大脑连接与行为配置。"""

    enabled: bool = False
    base_url: str = "https://api.deepseek.com/v1"
    api_key: str = ""
    model: str = "deepseek-chat"
    timeout_s: float = 8.0
    allow_auto_sell: bool = False
    memory_enabled: bool = True
    parse_effects: bool = True
    table_rescue: bool = False  # 兼容旧字段：table_mode 未显式设置时 True 映射为 "rescue"
    table_mode: str = "off"     # "off"(仅本地) | "rescue"(仅生死局) | "always"(常规出牌全程 AI，除一击斩杀秒出)
    reasoning_effort: str = "none"  # "none"(关闭思考·最省最快·推荐) | "low" | "minimal" | "default"(服务端默认)

    def normalized(self) -> AISettings:
        mode = str(self.table_mode or "").strip().lower()
        if mode not in AI_TABLE_MODES:
            mode = "rescue" if self.table_rescue else "off"
        elif mode == "off" and self.table_rescue:
            mode = "rescue"
        effort = str(self.reasoning_effort or "").strip().lower()
        if effort not in AI_REASONING_EFFORTS:
            effort = "none"
        return AISettings(
            enabled=bool(self.enabled),
            base_url=str(self.base_url or "").strip(),
            api_key=str(self.api_key or "").strip(),
            model=str(self.model or "").strip(),
            timeout_s=max(2.0, min(60.0, float(self.timeout_s or 8.0))),
            allow_auto_sell=bool(self.allow_auto_sell),
            memory_enabled=bool(self.memory_enabled),
            parse_effects=bool(self.parse_effects),
            table_rescue=(mode != "off"),
            table_mode=mode,
            reasoning_effort=effort,
        )

    @property
    def is_local_endpoint(self) -> bool:
        try:
            host = (urllib.parse.urlparse(self.base_url).hostname or "").lower()
        except Exception:
            host = ""
        return host in ("127.0.0.1", "localhost", "::1")

    @property
    def is_ready(self) -> bool:
        """判断配置是否具备发起请求的最低条件（本地 Ollama/localhost 允许空 Key）。"""
        if not self.enabled or not self.base_url or not self.model:
            return False
        return bool(self.api_key) or self.is_local_endpoint


class AIClientError(RuntimeError):
    """AI 接口调用或响应解析异常（绝不含 API Key）。"""


def _endpoint_url(base_url: str) -> str:
    base = str(base_url or "").strip().rstrip("/")
    if not base:
        raise AIClientError("AI Base URL 未配置")
    if base.endswith("/chat/completions"):
        return base
    # 若用户只填了纯域名（如 https://cn.sidrune.ai），业界绝大多数 OpenAI 兼容网关位于 /v1/chat/completions
    parsed = urllib.parse.urlparse(base)
    if parsed.scheme and parsed.netloc and parsed.path in ("", "/"):
        return f"{base}/v1/chat/completions"
    return f"{base}/chat/completions"


def _models_endpoint_url(base_url: str) -> str:
    base = str(base_url or "").strip().rstrip("/")
    if not base:
        raise AIClientError("AI Base URL 未配置")
    if base.endswith("/chat/completions"):
        base = base[: -len("/chat/completions")]
    if base.endswith("/models"):
        return base
    parsed = urllib.parse.urlparse(base)
    if parsed.scheme and parsed.netloc and parsed.path in ("", "/"):
        return f"{base}/v1/models"
    return f"{base}/models"


def _safe_host(url: str) -> str:
    try:
        parsed = urllib.parse.urlparse(url)
        return parsed.netloc or url[:32]
    except Exception:
        return "unknown-host"


_SSL_CTX_LOCK = threading.Lock()
_SHARED_SSL_CTX: ssl.SSLContext | None = None


def _build_ssl_context() -> ssl.SSLContext:
    """构造带 certifi 兜底的共享 SSL 上下文，避免打包环境依赖缺失的默认 CA 路径。"""
    global _SHARED_SSL_CTX
    with _SSL_CTX_LOCK:
        if _SHARED_SSL_CTX is not None:
            return _SHARED_SSL_CTX
        ctx: ssl.SSLContext | None = None
        try:
            import certifi

            cafile = str(certifi.where() or "").strip()
            if cafile and os.path.isfile(cafile):
                ctx = ssl.create_default_context(cafile=cafile)
        except Exception as exc:
            log.warning("[红藤·AI] 加载 certifi 根证书失败，回退系统默认证书：%s", exc)
        if ctx is None:
            ctx = ssl.create_default_context()
        _SHARED_SSL_CTX = ctx
        return ctx


def _urlopen_with_ssl(req: urllib.request.Request, timeout_s: float):
    """按协议按需注入共享 SSL 上下文，兼容代理与打包运行环境。"""
    if str(req.full_url or "").lower().startswith("https://"):
        return urllib.request.urlopen(req, timeout=float(timeout_s), context=_build_ssl_context())
    return urllib.request.urlopen(req, timeout=float(timeout_s))


class _KeepAliveHttpPool:
    """零第三方依赖的 HTTP/HTTPS Keep-Alive 长连接池（支持 Gzip 解压、空闲过期与断线无感重连）。

    大幅省去同主机重复 TCP + TLS 握手开销（每次直省 ~300~600ms）；
    检测到系统代理（HTTP_PROXY/HTTPS_PROXY）时自动交由 urllib.request 走代理通道。
    """

    def __init__(self, *, idle_ttl_s: float = 45.0, max_per_host: int = 4) -> None:
        self._idle_ttl_s = float(idle_ttl_s)
        self._max_per_host = max(1, int(max_per_host))
        self._lock = threading.Lock()
        self._pool: dict[tuple[str, str, int], list[tuple[http.client.HTTPConnection, float]]] = {}
        self._ssl_ctx: ssl.SSLContext | None = None

    def _get_ssl_ctx(self) -> ssl.SSLContext:
        if self._ssl_ctx is None:
            self._ssl_ctx = _build_ssl_context()
        return self._ssl_ctx

    def _acquire(self, key: tuple[str, str, int], timeout_s: float) -> tuple[http.client.HTTPConnection, bool]:
        now = time.monotonic()
        with self._lock:
            bucket = self._pool.get(key)
            while bucket:
                conn, ts = bucket.pop()
                if (now - ts) <= self._idle_ttl_s and conn.sock is not None:
                    conn.timeout = timeout_s
                    try:
                        conn.sock.settimeout(timeout_s)
                    except Exception:
                        pass
                    return conn, True
                try:
                    conn.close()
                except Exception:
                    pass
        scheme, host, port = key
        if scheme == "https":
            return http.client.HTTPSConnection(host, port, timeout=timeout_s, context=self._get_ssl_ctx()), False
        return http.client.HTTPConnection(host, port, timeout=timeout_s), False

    def _release(self, key: tuple[str, str, int], conn: http.client.HTTPConnection) -> None:
        now = time.monotonic()
        with self._lock:
            bucket = self._pool.setdefault(key, [])
            if len(bucket) < self._max_per_host and conn.sock is not None:
                bucket.append((conn, now))
                return
        try:
            conn.close()
        except Exception:
            pass

    def request(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout_s: float,
    ) -> tuple[int, str]:
        # 最多尝试 3 轮：支持 301/302/307/308 自动跟随重定向（最多 2 次）及旧长连接断开无感重连
        cur_url = url
        redirects = 0
        for attempt in range(3):
            parsed = urllib.parse.urlparse(cur_url)
            scheme = (parsed.scheme or "https").lower()
            host = parsed.hostname or ""
            if not host:
                raise AIClientError(f"无效的接口地址：{cur_url[:48]}")
            port = parsed.port or (443 if scheme == "https" else 80)
            path = parsed.path or "/"
            if parsed.query:
                path = f"{path}?{parsed.query}"
            key = (scheme, host, int(port))

            req_headers = dict(headers)
            req_headers.setdefault("Connection", "keep-alive")
            req_headers.setdefault("Accept-Encoding", "gzip")

            conn, reused = self._acquire(key, float(timeout_s))
            try:
                conn.request(method, path, body=body, headers=req_headers)
                resp = conn.getresponse()
                status = int(resp.status)
                raw = resp.read()
                enc = str(resp.getheader("Content-Encoding") or "").lower()
                conn_hdr = str(resp.getheader("Connection") or "").lower()
                loc_hdr = str(resp.getheader("Location") or "").strip()
                if "gzip" in enc and raw:
                    try:
                        raw = gzip.decompress(raw)
                    except Exception:
                        pass
                text = raw.decode("utf-8", errors="replace")
                if "close" in conn_hdr or resp.will_close:
                    try:
                        conn.close()
                    except Exception:
                        pass
                else:
                    self._release(key, conn)
                if status in (301, 302, 307, 308) and loc_hdr and redirects < 2:
                    cur_url = urllib.parse.urljoin(cur_url, loc_hdr)
                    redirects += 1
                    continue
                return status, text
            except (
                http.client.RemoteDisconnected,
                http.client.BadStatusLine,
                http.client.IncompleteRead,
                http.client.HTTPException,
                ConnectionResetError,
                BrokenPipeError,
            ) as exc:
                try:
                    conn.close()
                except Exception:
                    pass
                if reused and attempt == 0:
                    continue
                raise AIClientError(f"连接 {_safe_host(cur_url)} 中断：{exc}") from exc
            except TimeoutError as exc:
                try:
                    conn.close()
                except Exception:
                    pass
                raise AIClientError(f"请求 {_safe_host(cur_url)} 超时（>{timeout_s:.1f}s）") from exc
            except OSError as exc:
                try:
                    conn.close()
                except Exception:
                    pass
                log.warning(
                    "[红藤·AI] 长连接网络异常（%s %s）：%r（errno=%s filename=%r）\n%s",
                    method,
                    _safe_host(cur_url),
                    exc,
                    getattr(exc, "errno", None),
                    getattr(exc, "filename", None),
                    traceback.format_exc(),
                )
                raise AIClientError(f"网络异常（{_safe_host(cur_url)}）：{exc}") from exc
        raise AIClientError(f"连接 {_safe_host(url)} 失败")


_HTTP_POOL = _KeepAliveHttpPool()


def _should_use_keepalive_pool(url: str) -> bool:
    """无系统代理时优先启用 Keep-Alive 长连接池；存在代理配置时自动回退 urllib 走代理。"""
    try:
        scheme = (urllib.parse.urlparse(url).scheme or "").lower()
        if scheme not in ("http", "https"):
            return False
        proxies = urllib.request.getproxies()
        return not bool(proxies.get(scheme) or proxies.get("all"))
    except Exception:
        return False


def _default_urllib_get_transport(
    url: str,
    headers: dict[str, str],
    timeout_s: float,
) -> tuple[int, str]:
    if _should_use_keepalive_pool(url):
        return _HTTP_POOL.request("GET", url, headers, None, float(timeout_s))
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with _urlopen_with_ssl(req, float(timeout_s)) as resp:
            status = int(getattr(resp, "status", 200))
            text = resp.read().decode("utf-8", errors="replace")
            return status, text
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        return int(exc.code), err_body
    except urllib.error.URLError as exc:
        log.warning(
            "[红藤·AI] GET 连接失败（%s）：%r",
            _safe_host(url),
            exc.reason,
        )
        raise AIClientError(f"连接 {_safe_host(url)} 失败：{exc.reason}") from exc
    except TimeoutError as exc:
        raise AIClientError(f"请求 {_safe_host(url)} 超时（>{timeout_s:.1f}s）") from exc
    except OSError as exc:
        log.warning(
            "[红藤·AI] GET 网络异常（%s）：%r（errno=%s filename=%r）\n%s",
            _safe_host(url),
            exc,
            getattr(exc, "errno", None),
            getattr(exc, "filename", None),
            traceback.format_exc(),
        )
        raise AIClientError(f"网络异常（{_safe_host(url)}）：{exc}") from exc


def _sort_and_filter_models(raw_ids: Sequence[str]) -> list[str]:
    """去重、过滤明显非对话模型，并把快响应 JSON 对话模型排到下拉列表前排。"""
    seen: set[str] = set()
    uniq: list[str] = []
    for m in raw_ids:
        mid = str(m or "").strip()
        if mid and mid not in seen:
            seen.add(mid)
            uniq.append(mid)
    if not uniq:
        return []

    chat_only = [
        m for m in uniq if not any(tok in m.lower() for tok in _NON_CHAT_MODEL_TOKENS)
    ]
    pool = chat_only if chat_only else uniq

    def _rank_key(mid: str) -> tuple[int, int, str]:
        low = mid.lower()
        is_slow = 1 if any(tok in low for tok in _SLOW_REASONING_TOKENS) else 0
        pref_idx = len(_FAST_CHAT_PREFER_TOKENS)
        for idx, tok in enumerate(_FAST_CHAT_PREFER_TOKENS):
            if tok in low:
                pref_idx = idx
                break
        return (is_slow, pref_idx, low)

    return sorted(pool, key=_rank_key)


def _extract_model_ids(body: str) -> list[str]:
    """兼容标准 OpenAI ``{"data": [{"id": ...}]}`` 与 Ollama ``{"models": [{"name": ...}]}`` 响应格式。"""
    try:
        parsed = json.loads(body)
    except Exception as exc:
        raise AIClientError(f"模型列表返回非 JSON 内容：{exc}") from exc
    ids: list[str] = []
    if isinstance(parsed, dict):
        data = parsed.get("data")
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and item.get("id"):
                    ids.append(str(item["id"]))
                elif isinstance(item, str):
                    ids.append(item)
        models = parsed.get("models")
        if isinstance(models, list):
            for item in models:
                if isinstance(item, dict):
                    val = item.get("id") or item.get("name") or item.get("model")
                    if val:
                        ids.append(str(val))
                elif isinstance(item, str):
                    ids.append(item)
    elif isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict) and item.get("id"):
                ids.append(str(item["id"]))
            elif isinstance(item, str):
                ids.append(item)
    return _sort_and_filter_models(ids)


def fetch_available_models(
    settings: AISettings,
    *,
    get_transport: GetTransportFn | None = None,
) -> tuple[bool, list[str], str]:
    """测试 API Key 并拉取该端点当前可调用的对话模型列表（用于界面下拉选择）。"""
    cfg = settings.normalized()
    if not cfg.base_url:
        return False, [], "请先填写或选择 Base URL。"
    if not cfg.api_key and not cfg.is_local_endpoint:
        return False, [], "外部接口请先填写 API Key（本地 Ollama 127.0.0.1 可留空）。"

    transport: GetTransportFn = get_transport or _default_urllib_get_transport
    headers: dict[str, str] = {
        "Accept": "application/json",
        "User-Agent": "SVHP-Redvine-Advisor/1.0",
    }
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"

    try:
        url = _models_endpoint_url(cfg.base_url)
        t0 = time.perf_counter()
        status, body = transport(url, headers, cfg.timeout_s)
        # 本地 Ollama 旧版端口若 /v1/models 返回 404，优先回退 /api/tags
        if status == 404 and cfg.is_local_endpoint:
            parsed_u = urllib.parse.urlparse(url)
            tags_url = f"{parsed_u.scheme}://{parsed_u.netloc}/api/tags"
            status, body = transport(tags_url, headers, cfg.timeout_s)
        # 若自动补了 /v1/models 返回 404/405，回退无 /v1 的根路径 /models；反之亦然
        if status in (404, 405) and url.endswith("/v1/models"):
            alt_url = url[: -len("/v1/models")] + "/models"
            s_alt, b_alt = transport(alt_url, headers, cfg.timeout_s)
            if 200 <= s_alt < 300:
                status, body = s_alt, b_alt
        elif status in (404, 405) and "/v1/" not in url.lower() and url.endswith("/models"):
            v1_url = url[: -len("/models")] + "/v1/models"
            s_v1, b_v1 = transport(v1_url, headers, cfg.timeout_s)
            if 200 <= s_v1 < 300:
                status, body = s_v1, b_v1
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if status in (401, 403):
            return False, [], f"API Key 验证失败（HTTP {status}），请检查 Key 是否正确或已开通权限。"
        if status < 200 or status >= 300:
            snippet = re.sub(r"\s+", " ", body or "")[:140]
            return False, [], f"获取模型列表失败（HTTP {status}）：{snippet or '该接口可能未开放 /models，可在模型框手动输入名称'}"

        models = _extract_model_ids(body)
        if not models:
            return False, [], "API Key 可连通，但服务端返回的可用模型列表为空，请在模型下拉框手动填写模型名称。"

        return (
            True,
            models,
            f"API Key 验证通过（{elapsed_ms:.0f}ms），已找到 {len(models)} 个可用模型，请在下拉列表选择（已优先置顶快响应对话模型）。",
        )
    except Exception as exc:
        return False, [], f"检测 API Key 失败：{exc}"


def _default_urllib_transport(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_s: float,
) -> tuple[int, str]:
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if _should_use_keepalive_pool(url):
        return _HTTP_POOL.request("POST", url, headers, body, float(timeout_s))
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with _urlopen_with_ssl(req, float(timeout_s)) as resp:
            status = int(getattr(resp, "status", 200))
            text = resp.read().decode("utf-8", errors="replace")
            return status, text
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        return int(exc.code), err_body
    except urllib.error.URLError as exc:
        log.warning(
            "[红藤·AI] POST 连接失败（%s）：%r",
            _safe_host(url),
            exc.reason,
        )
        raise AIClientError(f"连接 {_safe_host(url)} 失败：{exc.reason}") from exc
    except TimeoutError as exc:
        raise AIClientError(f"请求 {_safe_host(url)} 超时（>{timeout_s:.1f}s）") from exc
    except OSError as exc:
        log.warning(
            "[红藤·AI] POST 网络异常（%s）：%r（errno=%s filename=%r）\n%s",
            _safe_host(url),
            exc,
            getattr(exc, "errno", None),
            getattr(exc, "filename", None),
            traceback.format_exc(),
        )
        raise AIClientError(f"网络异常（{_safe_host(url)}）：{exc}") from exc


def _try_parse_json_dict(raw: str) -> dict[str, Any] | None:
    """尝试解析 JSON 字典，兼容大模型偶发尾逗号（如 '[1,]' / ',}'）。"""
    for candidate in (raw, re.sub(r",\s*([}\]])", r"\1", raw)):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue
    return None


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """从大模型回复文本中容错提取有效 JSON 对象（自动剥离 <think> 思考块，兼容 ```json 代码块、尾逗号与前后解释文本）。"""
    text = str(raw_text or "").strip()
    if not text:
        raise AIClientError("AI 返回空内容")

    # 剥离思考模型可能输出的 <think>...</think> 推理块，避免思考过程中举例写的花括号干扰正式输出
    stripped = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    if stripped:
        text = stripped

    # 1) 直接解析整段文本
    direct = _try_parse_json_dict(text)
    if direct is not None:
        return direct

    # 2) 提取 Markdown 代码块（优先最后一个，防止正文前部举例干扰）
    fences = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    for block in reversed(fences):
        parsed = _try_parse_json_dict(block)
        if parsed is not None:
            return parsed

    # 3) 括号配对扫描所有顶层完整 JSON 对象，优先取合法对象（多个时倾向最后一个正式输出）
    candidates: list[dict[str, Any]] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        depth = 0
        in_str = False
        esc = False
        matched_end = -1
        for j in range(i, n):
            ch = text[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    matched_end = j
                    break
        if matched_end > i:
            parsed = _try_parse_json_dict(text[i : matched_end + 1])
            if parsed is not None:
                candidates.append(parsed)
            i = matched_end + 1
        else:
            break
    if candidates:
        return candidates[-1]
    raise AIClientError("AI 响应中未能解析出有效 JSON 对象")


def _extract_choice_texts(resp: Mapping[str, Any]) -> tuple[str, str, str]:
    """从 Chat Completions 响应中提取 ``(content, reasoning_content, finish_reason)``。"""
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return "", "", ""
    c0 = choices[0]
    finish_reason = str(c0.get("finish_reason") or "").strip()
    msg = c0.get("message")
    if not isinstance(msg, dict):
        return "", "", finish_reason

    def _flatten(val: Any) -> str:
        if isinstance(val, str):
            return val
        if isinstance(val, list):
            parts: list[str] = []
            for part in val:
                if isinstance(part, dict):
                    txt = part.get("text") or part.get("content") or ""
                    if txt:
                        parts.append(str(txt))
                elif isinstance(part, str):
                    parts.append(part)
            return "".join(parts)
        return ""

    content = _flatten(msg.get("content"))
    reasoning = _flatten(msg.get("reasoning_content") or msg.get("reasoning"))
    return content, reasoning, finish_reason


# 会话级端点路径自适应缓存：记住实际命中的 /v1 或根路径，避免重复 404 探测
_ENDPOINT_RESOLVED_URL: dict[str, str] = {}
# 会话级推理参数不支持缓存：(host, model_low, field_or_effort)，避免对不支持字段的网关重复 400 试错
_REASONING_UNSUPPORTED: set[tuple[str, str, str]] = set()

_REASONING_REJECT_TOKENS: tuple[str, ...] = (
    "reasoning", "effort", "thinking", "enable_thinking", "unknown", "unsupported",
    "invalid", "unrecognized", "extra_forbidden", "not allowed",
    "enum", "param", "field", "schema", "推理", "思考",
)


def _desired_reasoning_params(model: str, effort: str) -> dict[str, Any]:
    """根据模型系列与推理档位构造多厂商兼容的控思考/关思考参数。

    说明：DeepSeek V3.2/V4 与 GLM 系列往往忽略 reasoning_effort="low" 而继续深度思考，
    官方强关思考参数为 ``thinking: {"type": "disabled"}``；通义千问系为 ``enable_thinking: False``。
    """
    eff = str(effort or "").strip().lower()
    if eff not in ("none", "low", "minimal"):
        return {}
    mlow = str(model or "").strip().lower()
    if eff == "none":
        if "deepseek" in mlow or "glm" in mlow:
            return {"thinking": {"type": "disabled"}, "reasoning_effort": "none"}
        if "qwen" in mlow:
            return {"enable_thinking": False, "reasoning_effort": "none"}
        return {"reasoning_effort": "none"}
    return {"reasoning_effort": eff}


def _extract_usage_summary(resp: Mapping[str, Any]) -> dict[str, int]:
    """从响应 usage 字段提取输入、输出与思考 token 数，便于精准定位延迟来源。"""
    usage = resp.get("usage")
    if not isinstance(usage, Mapping):
        return {}
    out: dict[str, int] = {}
    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
        val = usage.get(k)
        if isinstance(val, (int, float)) and int(val) > 0:
            out[k] = int(val)
    details = usage.get("completion_tokens_details")
    if isinstance(details, Mapping):
        rt = details.get("reasoning_tokens")
        if isinstance(rt, (int, float)) and int(rt) > 0:
            out["reasoning_tokens"] = int(rt)
    rt_top = usage.get("reasoning_tokens")
    if "reasoning_tokens" not in out and isinstance(rt_top, (int, float)) and int(rt_top) > 0:
        out["reasoning_tokens"] = int(rt_top)
    return out


class OpenAICompatClient:
    """零第三方依赖的 OpenAI Chat Completions 兼容轻客户端（直连零试错、兼容思考型模型与中转网关）。"""

    def __init__(
        self,
        settings: AISettings,
        *,
        transport: TransportFn | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings.normalized()
        self._transport: TransportFn = transport or _default_urllib_transport
        self._sleep_fn = sleep_fn
        self.last_attempts: int = 0
        self.last_usage: dict[str, int] = {}

    def _post_with_path_fallback(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        *,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str]:
        resolved = _ENDPOINT_RESOLVED_URL.get(url, url)
        eff_timeout = max(2.0, float(self.settings.timeout_s if timeout_s is None else timeout_s))
        self.last_attempts += 1
        status, body = self._transport(resolved, headers, payload, eff_timeout)
        # 双向路径兼容：自动补的 /v1/chat/completions 若 404 则试无 /v1；反之亦然，并记住命中的最快路径
        if status in (404, 405):
            alt_url = ""
            if resolved.endswith("/v1/chat/completions"):
                alt_url = resolved[: -len("/v1/chat/completions")] + "/chat/completions"
            elif "/v1/" not in resolved.lower() and resolved.endswith("/chat/completions"):
                alt_url = resolved[: -len("/chat/completions")] + "/v1/chat/completions"
            if alt_url:
                self.last_attempts += 1
                s2, b2 = self._transport(alt_url, headers, payload, eff_timeout)
                if 200 <= s2 < 300:
                    _ENDPOINT_RESOLVED_URL[url] = alt_url
                    return s2, b2, alt_url
        return status, body, resolved

    def format_usage_diag(self) -> str:
        """返回简洁的请求次数与 Token 诊断文本（用于日志快速定位思考过长或重试延迟）。"""
        parts: list[str] = []
        if self.last_attempts > 1:
            parts.append(f"请求{self.last_attempts}次")
        if self.last_usage.get("reasoning_tokens"):
            parts.append(f"思考{self.last_usage['reasoning_tokens']}tok")
        elif self.last_usage.get("completion_tokens"):
            parts.append(f"出{self.last_usage['completion_tokens']}tok")
        return ", ".join(parts)

    def chat_json(
        self,
        *,
        system_prompt: str,
        user_payload: Mapping[str, Any],
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> tuple[dict[str, Any], float]:
        """发送结构化 JSON 对话请求（单次总耗时严格受 timeout_s 约束，支持多厂商关思考参数自动降级），返回 ``(JSON 字典, 耗时毫秒)``。"""
        url = _endpoint_url(self.settings.base_url)
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "SVHP-Redvine-Advisor/1.0",
        }
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"

        eff_max_tokens = max(1024, int(max_tokens))
        # 紧凑无空格 JSON 减少输入 Token，直接走通用标准请求一步直达
        base_payload: dict[str, Any] = {
            "model": self.settings.model,
            "temperature": float(temperature),
            "max_tokens": eff_max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, separators=(",", ":"))},
            ],
        }
        host_key = _safe_host(url)
        model_low = self.settings.model.lower()
        effort = self.settings.reasoning_effort
        desired_params = _desired_reasoning_params(self.settings.model, effort)
        sent_keys: list[str] = []
        if (host_key, model_low, effort) not in _REASONING_UNSUPPORTED:
            for pk, pv in desired_params.items():
                if (host_key, model_low, pk) not in _REASONING_UNSUPPORTED:
                    base_payload[pk] = pv
                    sent_keys.append(pk)

        self.last_attempts = 0
        self.last_usage = {}
        t0 = time.perf_counter()
        deadline = t0 + self.settings.timeout_s
        status, body, used_url = self._post_with_path_fallback(url, headers, base_payload, timeout_s=self.settings.timeout_s)

        # 若目标网关/模型不接受某个推理/关思考字段（HTTP 400/422），精准剥离被拒字段并会话缓存，保留有效字段重试
        while sent_keys and status in (400, 422):
            low_body = (body or "").lower()
            if not any(tok in low_body for tok in _REASONING_REJECT_TOKENS):
                break
            mentioned = [k for k in sent_keys if k in low_body]
            if mentioned:
                drop_keys = mentioned
            elif len(sent_keys) > 1 and "reasoning_effort" in sent_keys:
                # 多字段并存且未指明字段名时，先剥 reasoning_effort 保留官方主控字段 thinking / enable_thinking
                drop_keys = ["reasoning_effort"]
            else:
                drop_keys = list(sent_keys)
            for dk in drop_keys:
                base_payload.pop(dk, None)
                if dk in sent_keys:
                    sent_keys.remove(dk)
                _REASONING_UNSUPPORTED.add((host_key, model_low, dk))
            if not sent_keys:
                _REASONING_UNSUPPORTED.add((host_key, model_low, effort))
            rem_after_400 = deadline - time.perf_counter()
            if rem_after_400 < 2.0:
                break
            status, body, used_url = self._post_with_path_fallback(
                used_url,
                headers,
                base_payload,
                timeout_s=rem_after_400,
            )

        # 对中转站瞬态服务端错误（HTTP 429/502/503/504，如 billing_service_error）在总超时预算内短退避重试最多 2 次
        transient_delays = (0.6, 1.2)
        for delay_s in transient_delays:
            if status not in (429, 502, 503, 504):
                break
            rem_transient = deadline - time.perf_counter()
            if rem_transient < delay_s + 2.5:
                break
            self._sleep_fn(delay_s)
            rem_after_sleep = deadline - time.perf_counter()
            if rem_after_sleep < 2.0:
                break
            status, body, used_url = self._post_with_path_fallback(
                used_url,
                headers,
                base_payload,
                timeout_s=rem_after_sleep,
            )

        if status < 200 or status >= 300:
            snippet = re.sub(r"\s+", " ", body or "")[:160]
            raise AIClientError(f"HTTP {status}（{_safe_host(used_url)}）：{snippet or '请求失败'}")

        try:
            resp = json.loads(body)
        except Exception as exc:
            raise AIClientError(f"服务端返回非 JSON 响应：{exc}") from exc

        if isinstance(resp, dict):
            self.last_usage = _extract_usage_summary(resp)
        content, reasoning, finish_reason = _extract_choice_texts(resp) if isinstance(resp, dict) else ("", "", "")

        # 仅当思考模型确实因 max_tokens 不足导致 content 为空且 finish_reason=length，
        # 且剩余总超时预算足够（>=4s）时，才在剩余预算内扩容至 4096 重试 1 次，严禁突破用户设定的 timeout_s 翻倍卡死
        rem_budget = deadline - time.perf_counter()
        if not content.strip() and finish_reason == "length" and eff_max_tokens < 4096 and rem_budget >= 4.0:
            retry_payload = dict(base_payload, max_tokens=4096)
            try:
                s2, b2, u2 = self._post_with_path_fallback(used_url, headers, retry_payload, timeout_s=rem_budget)
                if 200 <= s2 < 300:
                    resp2 = json.loads(b2)
                    if isinstance(resp2, dict):
                        self.last_usage = _extract_usage_summary(resp2)
                        c2, r2, f2 = _extract_choice_texts(resp2)
                        if c2.strip() or r2.strip():
                            resp, content, reasoning, finish_reason, used_url = resp2, c2, r2, f2, u2
            except Exception:
                pass

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if content.strip():
            return extract_json_object(content), elapsed_ms

        # 若思考模型仅输出在 reasoning_content 中且末尾已写出合法 JSON，尝试兜底抽取
        if reasoning.strip():
            try:
                return extract_json_object(reasoning), elapsed_ms
            except AIClientError:
                pass
            if finish_reason == "length":
                raise AIClientError(
                    "AI 思考过程过长耗尽了 token（finish_reason=length），未能输出正文；"
                    "建议切换无长思考的快响应模型（如 deepseek-chat / flash / mini）"
                )
            raise AIClientError(
                f"AI 仅返回了思考内容未输出 JSON 正文（finish_reason={finish_reason or 'unknown'}），"
                "建议切换标准对话模型"
            )

        if isinstance(resp, dict) and "error" in resp:
            err_msg = str(resp.get("error"))[:140]
            raise AIClientError(f"接口返回错误：{err_msg}")
        if isinstance(resp, dict) and "choices" not in resp:
            keys = ",".join(list(resp.keys())[:5])
            raise AIClientError(
                f"响应缺少 choices 字段（返回键：{keys or '空'}），请检查 Base URL 是否正确"
            )
        raise AIClientError(
            f"AI 返回空内容（finish_reason={finish_reason or 'empty'}）；"
            "若该模型为思考模型或中转站限流，建议更换快速对话模型再试"
        )


# ---------- 1. 商店 AI 战略大脑 ----------

@dataclass(frozen=True)
class AIShopPlan:
    """经过本地强校验后的商店 AI 战略决策。"""

    sell_owned_slots: tuple[int, ...]  # 0-indexed 在场知情者槽位（仅在 allow_auto_sell=True 且非宿命时有效）
    buy_slots: tuple[int, ...]         # 0-indexed 商店商品槽位，按购买先后顺序排列
    should_reroll: bool
    directive: StrategyDirective
    reason: str
    elapsed_ms: float = 0.0
    used_memories: int = 0
    diag: str = ""


_SHOP_SYSTEM_PROMPT = """你是肉鸽扑克构筑玩法「红藤秘弈」（传闻×可信度计分，类 Balatro）的商店参谋。请极简思考、快速决策，严禁冗长推理，仅输出单个精简 JSON。

输入格式：
- owned_informants 每项为 "0-based槽位:名称[角色标签][宿命禁卖](描述)"；
- shop_offers 每项为 "0-based槽位[kind/品类,角色标签或升某牌型,价格或免费或已售罄] 名称:描述"。

核心规则：
1. 得分=(传闻)×(可信度)×独立乘算。中后期(R4+)必须拿到≥2张常驻/成长独立乘算核([乘算核]/[成长乘算])并填满知情者槽位，否则必死于R10+！注意[末手乘算](仅最后1手×3)前3手不生效，仅算0.5张乘算！
2. 牌型可行性与饮品禁买铁律（极其重要！）：
   - **严禁花钱购买标注「极难凑禁买」的冷门难凑牌型饮品**！四家族(四条/四彩拉格)、族中秘闻(同花顺/完美拉格)、五条、同花葫芦、同花五条在实战52张牌中几乎凑不出来，散证(单牌/孤独拉格)上限极低；只要它们要花线索，哪怕商店第一次出现或预算充裕，也**必须选择不买**（仅「免费」0线索时可白拿）！
   - 严禁望文生义误判饮品牌型（以 shop_offers 方括号内标注的「升XX」为准），只买真正契合主攻高上限常用牌型（同花/三二互补/顺子/两对/三条）的饮品！
   - R1~R3 前期资金紧张且知情者远未满槽时，优先买核心知情者与守 5/10/15/20/25 利息(04边沁无利息)，切勿花光线索买非核心饮品导致攒不起利息和刷不起店！
3. 流派协同与互斥铁律：务必核对在场核心知情者的触发条件，严禁流派互斥与杂烩乱买！
   - 持有四花色乘算核(如博爱)时，主攻四花色顺子/三二互补/两对，严禁走单花色同花(同花仅1花色，与四花色天然互斥，绝不买同花饮品或单色染色火漆)；
   - 持有奇偶(如偶数至上)/人头(如加冕)/特定牌型(如三位之冠)知情者时，优先买同体系卡与对应高上限牌型饮品，切勿杂烩乱买无协同卡。
4. 严禁自杀换卡与禁卖锁死槽位：
   - 绝不允许卖掉[乘算核]/[成长乘算](如火漆收藏家、博爱、加冕)去换[白板](如霜雪之冠、血蔷之冠、储君之冠)！满槽换购优先卖非宿命[白板]/[经济]或低分[强加算](评<15)去换[乘算核]/[成长乘算]，且**买几张新知情者最多腾几个槽，绝不买1卖2导致槽位亏空**；
   - 当 allow_auto_sell=false 且仅剩最后 1~2 个珍贵空槽但有效乘算不足时，绝不再买普通[白板]或纯[经济]卡(如白银生长)占死最后槽位，剩余空槽必须留给独立乘算核([乘算核]/[成长乘算])！
5. 经济复利与刷新铁律（极其重要！）：
   - 非 04 边沁角色每 5 线索每回合给 +1 利息（25 线索封顶 +5 息，整局复利价值 40+ 线索！）。
   - **早中期（R1~R6）只要当前战力已稳过下关且未攒满 25 线索，严禁空刷把存款砸穿利息线！**先攒满 25 线索吃满复利，再拿超额线索（>25）高频刷新找乘算核；
   - **严禁穷刷**：非危急期刷完余额必须仍够买得起核心知情者（>=6 线索），绝不花最后几块去刷店看图却买不起！
   - 只要超额线索 >= 刷新费（或战力危急 / 后期 R7+ 有效乘算 < 2.0）且本页无强核，再积极设 should_reroll=true，严禁囤积 >25 线索不刷！
6. 免费、满槽与字段一致性硬规则：标注「免费」且非「已售罄」的商品为0线索白拿，有益且不占死禁卖最后空槽时优先购入；sell_owned_slots仅用于腾槽买更好的新知情者(informant)，绝不卖知情者买火漆/饮品；严禁买已售罄/超预算/满槽卡；严禁卖[宿命禁卖]卡；allow_auto_sell=false时sell_owned_slots必须为[]；buy_slots/sell_owned_slots/should_reroll必须与reason严格一致；**无留手/指定点数知情者时，strategy.prefer_ranks 与 hold_ranks 必须留空 []，严禁随手乱填干扰弃牌！**

严格输出JSON：
{"sell_owned_slots":[0-based槽位或空],"buy_slots":[按顺位0-based商品槽位或空],"should_reroll":false,"strategy":{"archetype":"流派简称","target_hands":["flush/full_house/straight/two_pair/one_pair/three_of_a_kind等"],"target_suit":"star/moon/feather/rose或null","prefer_ranks":[],"hold_ranks":[],"prefer_zero_discard":false,"wax_priority":"suit_convert/play_buff/hold_buff/destroy/copy/clue_double或空","preferred_order":["仅在存在复制相邻/上方/下方等位置联动卡时按名称从上到下列出，否则[]"]},"reason":"<=40字中文理由"}"""


def _parse_directive(raw: Any) -> StrategyDirective:
    if not isinstance(raw, Mapping):
        return StrategyDirective()
    arch = str(raw.get("archetype") or "").strip()[:36]
    hands_in = raw.get("target_hands") or ()
    hands: list[str] = []
    if isinstance(hands_in, (list, tuple)):
        for h in hands_in:
            hs = str(h or "").strip()
            if hs in HAND_TYPES_ORDER and hs not in hands:
                hands.append(hs)
    suit_raw = raw.get("target_suit")
    suit = str(suit_raw).strip().lower() if suit_raw is not None else ""
    target_suit = suit if suit in SUITS else None

    def _clean_ranks(val: Any) -> tuple[int, ...]:
        out: list[int] = []
        if isinstance(val, (list, tuple)):
            for x in val:
                try:
                    iv = int(x)
                except Exception:
                    continue
                if 2 <= iv <= 14 and iv not in out:
                    out.append(iv)
        return tuple(out[:5])

    wax_p = str(raw.get("wax_priority") or "").strip()
    if wax_p not in _VALID_WAX_PRIORITIES:
        wax_p = ""
    order_in = raw.get("preferred_order") or ()
    pref_order: list[str] = []
    if isinstance(order_in, (list, tuple)):
        for nm in order_in:
            s = str(nm or "").strip()[:32]
            if s and s not in pref_order:
                pref_order.append(s)
    notes = str(raw.get("notes") or "").strip()[:80]
    return StrategyDirective(
        archetype=arch,
        target_hands=tuple(hands[:3]),
        target_suit=target_suit,
        prefer_ranks=_clean_ranks(raw.get("prefer_ranks")),
        hold_ranks=_clean_ranks(raw.get("hold_ranks")),
        prefer_zero_discard=bool(raw.get("prefer_zero_discard", False)),
        wax_priority=wax_p,
        preferred_order=tuple(pref_order[:12]),
        notes=notes,
    )


def _stage_label(round_index: int, total_rounds: int, urgent: bool) -> str:
    if urgent:
        return "生死求生期（预估战力不足，需打破利息急找乘算/核心战力）"
    if round_index <= 2:
        return "前期成长（立稳起步战力并滚动利息）"
    if round_index < max(4, int(round(total_rounds * 0.72))):
        return "中期补强（锁定主攻流派、升牌型、补齐乘算）"
    return "后期冲刺（全力放大乘算倍率冲刺尾关）"


def _validate_shop_plan(
    raw: Mapping[str, Any],
    *,
    offers: Sequence[ShopOffer],
    clues: int,
    state: TableState,
    owned_informants: Sequence[InformantEffect],
    allow_auto_sell: bool,
    reroll_cost: int,
    rerolls_used: int,
    max_rerolls: int,
    elapsed_ms: float,
    used_memories: int,
    diag: str = "",
    urgent_reroll: bool = False,
    est_round_power: int = 0,
    next_est_target: int = 0,
) -> AIShopPlan | None:
    """对大模型返回的商店 JSON 执行硬规则合法性校验与安全裁切。"""
    offer_by_slot: dict[int, ShopOffer] = {int(o.slot_index): o for o in offers}

    # 1) 校验待出售在场知情者（严禁卖宿命卡，且严格遵守 allow_auto_sell 开关）
    sell_slots: list[int] = []
    if allow_auto_sell and isinstance(raw.get("sell_owned_slots"), (list, tuple)):
        for s in raw["sell_owned_slots"]:
            try:
                idx = int(s)
            except Exception:
                continue
            if idx in sell_slots or idx < 0 or idx >= len(owned_informants):
                continue
            eff = owned_informants[idx]
            if "宿命" in eff.raw_text or "无法卖出" in eff.raw_text:
                log.info("[红藤·AI] 安全拦截：忽略 AI 出售宿命知情者「%s」(槽位 %d) 的建议", eff.name, idx + 1)
                continue
            sell_slots.append(idx)
            if len(sell_slots) >= 2:
                break

    # 2) 预判 AI 拟购入的新知情者档位，严禁“卖乘算/成长核换普通白板”的自杀决策！
    raw_buy_infs: list[InformantEffect] = []
    if isinstance(raw.get("buy_slots"), (list, tuple)):
        for b in raw["buy_slots"]:
            try:
                slot = int(b)
            except Exception:
                continue
            off = offer_by_slot.get(slot)
            if off is None or off.sold_out or off.price < 0:
                continue
            k = off.kind if off.kind != "unknown" else classify_shop_offer_kind(off.name, off.text)
            if k == "informant":
                raw_buy_infs.append(parse_informant_effect(off.name, off.text))

    buying_any_xmult = any(informant_order_priority(e)[0] >= 2 for e in raw_buy_infs)
    best_new_inf_val = max((score_owned_informant(e) for e in raw_buy_infs), default=0.0)

    if sell_slots and raw_buy_infs:
        kept_sells: list[int] = []
        for idx in sell_slots:
            eff = owned_informants[idx]
            old_tier = informant_order_priority(eff)[0]
            old_val = score_owned_informant(eff)
            old_role = informant_role_tag(eff)
            # 硬红线 1：严禁卖掉在场乘算/成长乘算核（层级>=2）去换普通非乘算白板！
            if old_tier >= 2 and not buying_any_xmult:
                log.info(
                    "[红藤·AI] 安全拦截：严禁出售%s知情者「%s」(槽位 %d) 去换非乘算普通白板",
                    old_role,
                    eff.name,
                    idx + 1,
                )
                continue
            # 硬红线 2：非乘算换非乘算时，严禁卖明显更强的非经济旧卡去换更弱白板
            if not buying_any_xmult and old_role != "经济" and old_val >= best_new_inf_val + 4.0:
                log.info(
                    "[红藤·AI] 安全拦截：拒绝出售较高价值旧卡「%s」(评 %.1f) 去换低价值白板(评 %.1f)",
                    eff.name,
                    old_val,
                    best_new_inf_val,
                )
                continue
            kept_sells.append(idx)
        sell_slots = kept_sells

    # 3) 模拟预算与槽位，逐项校验 buy_slots
    est_sell_refund = len(sell_slots) * 2
    rem_clues = max(0, int(clues)) + est_sell_refund
    inf_used = max(0, int(state.informants_used) - len(sell_slots))
    wax_used = max(0, int(state.wax_used))
    target_xmult = 2.5 if (int(state.character_index) == 2 and int(state.informants_cap) >= 6) else 2.0
    sim_owned_infs: list[InformantEffect] = [
        eff for idx, eff in enumerate(owned_informants) if idx not in sell_slots
    ]
    sim_xmult_eff = effective_xmult_score(sim_owned_infs)

    buy_slots: list[int] = []
    raw_buys = raw.get("buy_slots")
    if isinstance(raw_buys, (list, tuple)):
        for b in raw_buys:
            try:
                slot = int(b)
            except Exception:
                continue
            if slot in buy_slots or slot not in offer_by_slot:
                continue
            off = offer_by_slot[slot]
            # 允许免费商品（price == 0，如游戏打折/赠礼刷出的免费知情者与火漆），严禁误拦截！
            if off.sold_out or off.price < 0 or off.price > rem_clues:
                continue
            kind = off.kind if off.kind != "unknown" else classify_shop_offer_kind(off.name, off.text)
            if kind == "informant":
                if inf_used >= state.informants_cap:
                    continue
                new_eff = parse_informant_effect(off.name, off.text)
                new_tier = informant_order_priority(new_eff)[0]
                new_role = informant_role_tag(new_eff)
                # 禁卖模式温和防自杀保护：R4+ 且仅剩最后 1~2 个珍贵空槽、有效乘算仍不足时，
                # 拦截把最后空槽填进纯经济或普通白板卡，确保留出空槽给后续独立乘算核！
                if (
                    not allow_auto_sell
                    and int(state.round_index) >= 4
                    and int(state.informants_cap) >= 3
                    and inf_used >= max(1, int(state.informants_cap) - 2)
                    and sim_xmult_eff < target_xmult
                    and new_tier < 2
                    and new_role in ("白板", "经济")
                ):
                    log.info(
                        "[红藤·AI] 安全拦截：禁卖模式 R%d 仅剩最后 %d 槽(%d/%d)且有效乘算 %.1f<%.1f，拒绝买入%s「%s」占死槽位",
                        int(state.round_index),
                        int(state.informants_cap) - inf_used,
                        inf_used,
                        int(state.informants_cap),
                        sim_xmult_eff,
                        target_xmult,
                        new_role,
                        off.name,
                    )
                    continue
                sim_owned_infs.append(new_eff)
                sim_xmult_eff = effective_xmult_score(sim_owned_infs)
            elif kind == "drink" and off.price > 0:
                drink_ht, _, _ = parse_drink_upgrade(off.name, off.text)
                owned_req_hands = {e.required_hand for e in sim_owned_infs if e.required_hand}
                # 硬护栏 1：绝不花钱买实战极难凑出/低上限的冷门牌型饮品（四家族/四条、族中秘闻/同花顺、五条、同花葫芦、同花五条、散证），
                # 除非在场确实拥有该牌型的专属知情者；0 线索免费商品不受限
                if drink_ht in HARD_UNRELIABLE_HANDS and drink_ht not in owned_req_hands:
                    log.info(
                        "[红藤·AI] 安全拦截：拒绝花 %d 线索购买极难凑/低上限牌型饮品「%s」(%s)",
                        off.price,
                        off.name,
                        HAND_TYPE_NAMES_ZH.get(drink_ht, drink_ht),
                    )
                    continue
                # 硬护栏 2：持有四花色乘算核且无同花乘算核时，禁止花钱买同花/同花顺饮品
                has_4s_now = any(e.condition_tag == "all_four_suits" and e.mult_cred > 1.0 for e in sim_owned_infs)
                has_fl_now = any(e.required_hand == "flush" and e.mult_cred > 1.0 for e in sim_owned_infs)
                if has_4s_now and not has_fl_now and drink_ht in ("flush", "straight_flush", "flush_house", "flush_five"):
                    log.info(
                        "[红藤·AI] 安全拦截：持有四花色核，拒绝花 %d 线索购买互斥同花饮品「%s」",
                        off.price,
                        off.name,
                    )
                    continue
                # 硬护栏 3：R1~R3 前期资金紧张且知情者未满槽（非 04 边沁无利息、非危急期），
                # 若买付费饮品会导致线索跌破 5 线索利息门槛且该饮品与在场知情者无直接牌型匹配，省钱留利息找乘算核
                if (
                    int(state.round_index) <= 3
                    and not urgent_reroll
                    and int(state.character_index) != 4
                    and inf_used < int(state.informants_cap)
                    and drink_ht not in owned_req_hands
                ):
                    cur_interest_line = min(25, (rem_clues // 5) * 5)
                    if cur_interest_line > 0 and (rem_clues - off.price) < cur_interest_line:
                        log.info(
                            "[红藤·AI] 安全拦截：前期 R%d 未满槽且买「%s」将跌破 %d 线索利息线，省钱优先找知情者",
                            int(state.round_index),
                            off.name,
                            cur_interest_line,
                        )
                        continue
            if kind == "wax" and wax_used >= state.wax_cap:
                continue
            buy_slots.append(slot)
            rem_clues -= off.price
            if kind == "informant":
                inf_used += 1
            elif kind == "wax":
                wax_used += 1

    # 严禁空卖或“卖知情者去买火漆/饮品”白损知情者槽位！
    # 仅当 buy_slots 中实际包含新知情者 (informant) 且卖卡是为了腾槽或补足该知情者预算时，才允许卖卡；
    # 同时严格控制最多只卖实际需要腾出的槽位数（或凑钱必需数），杜绝「买 1 卖 2」白白把 5/5 卖成 4/5！
    bought_inf_cnt = sum(
        1
        for s in buy_slots
        if (
            offer_by_slot[s].kind
            if offer_by_slot[s].kind != "unknown"
            else classify_shop_offer_kind(offer_by_slot[s].name, offer_by_slot[s].text)
        )
        == "informant"
    )
    buying_informant = bought_inf_cnt > 0
    if sell_slots and not buying_informant:
        log.info("[红藤·AI] 安全拦截：购入列表不含新知情者，拒绝无故出售在场知情者槽位 %s", [i + 1 for i in sell_slots])
        sell_slots = []
        # 重新校验不卖卡下的实际线索余量，防止把虚构卖卡回款花掉
        rem_clues = max(0, int(clues))
        safe_buys: list[int] = []
        wax_u2 = max(0, int(state.wax_used))
        for s in buy_slots:
            off = offer_by_slot[s]
            if off.price > rem_clues:
                continue
            k2 = off.kind if off.kind != "unknown" else classify_shop_offer_kind(off.name, off.text)
            if k2 == "wax" and wax_u2 >= state.wax_cap:
                continue
            safe_buys.append(s)
            rem_clues -= off.price
            if k2 == "wax":
                wax_u2 += 1
        buy_slots = safe_buys
    elif sell_slots and buying_informant:
        total_buy_cost = sum(max(0, int(offer_by_slot[s].price)) for s in buy_slots)
        cash_shortfall = max(0, total_buy_cost - max(0, int(clues)))
        need_for_cash = (cash_shortfall + 1) // 2 if cash_shortfall > 0 else 0
        free_inf_slots = max(0, int(state.informants_cap) - int(state.informants_used))
        need_for_slot = max(0, bought_inf_cnt - free_inf_slots)
        # 仅允许因「槽位不足需腾位」或「线索不足需凑钱」而卖卡：未满槽且预算充足时严禁白卖在场知情者
        max_allowed_sells = max(need_for_slot, need_for_cash)
        if len(sell_slots) > max_allowed_sells:
            if max_allowed_sells == 0:
                log.info(
                    "[红藤·AI] 安全拦截：未满槽(%d/%d)且线索充足(%d>=%d)，拒绝无故出售槽位 %s",
                    int(state.informants_used),
                    int(state.informants_cap),
                    int(clues),
                    total_buy_cost,
                    [ix + 1 for ix in sell_slots],
                )
                sell_slots = []
            else:
                # 按旧卡保留价值从低到高排序，仅卖最弱且确实需要的那几张，避免买 1 卖 2 槽位亏空
                ranked_sells = sorted(sell_slots, key=lambda ix: score_owned_informant(owned_informants[ix]))
                trimmed = ranked_sells[:max_allowed_sells]
                dropped = [ix + 1 for ix in sell_slots if ix not in trimmed]
                log.info(
                    "[红藤·AI] 安全拦截：本次仅需腾槽/凑钱卖 %d 张（买 %d 张新知情者），裁切多余卖卡槽位 %s，防止白白空槽",
                    max_allowed_sells,
                    bought_inf_cnt,
                    dropped,
                )
                sell_slots = trimmed
            rem_clues = max(0, int(clues)) + len(sell_slots) * 2 - total_buy_cost
            inf_used = max(0, int(state.informants_used) - len(sell_slots)) + bought_inf_cnt

    # 4) 校验刷新建议（不超刷新上限；危急/后期缺乘算时放宽刷后余量至 2 线索，因为商店常刷免费卡且可卖白板回血）
    want_reroll = bool(raw.get("should_reroll", False))
    bought_xmult_final = any(
        informant_order_priority(parse_informant_effect(offer_by_slot[s].name, offer_by_slot[s].text))[0] >= 2
        for s in buy_slots
        if (
            offer_by_slot[s].kind
            if offer_by_slot[s].kind != "unknown"
            else classify_shop_offer_kind(offer_by_slot[s].name, offer_by_slot[s].text)
        )
        == "informant"
    )
    # 防囤钱暴毙：战力危急且未买到乘算核、手头仍有充裕线索(>=刷新费+15)时，强制补刷寻找乘算核
    # 若用户关闭 allow_auto_sell 且知情者已满槽，无法买新知情者，绝不强制空刷烧线索！
    can_add_informant = allow_auto_sell or inf_used < state.informants_cap
    if (
        not want_reroll
        and urgent_reroll
        and can_add_informant
        and not bought_xmult_final
        and rem_clues >= int(reroll_cost) + 15
    ):
        want_reroll = True
    reason = str(raw.get("reason") or "").strip()[:120]
    min_after_reroll = 2 if urgent_reroll else 6
    early_power_safe = (
        not urgent_reroll
        and int(state.character_index) != 4
        and int(state.round_index) <= 6
        and int(est_round_power) > 0
        and int(next_est_target) > 0
        and int(est_round_power) >= int(next_est_target * 1.25)
    )
    early_interest_block = early_power_safe and rem_clues < (25 + int(reroll_cost))
    can_reroll = (
        want_reroll
        and not early_interest_block
        and rerolls_used < max(1, int(max_rerolls))
        and rem_clues >= int(reroll_cost) + min_after_reroll
    )
    if want_reroll and not can_reroll:
        if early_interest_block:
            blk_why = f"早中期战力充裕(估{int(est_round_power)}/下关{int(next_est_target)})且余钱{rem_clues}<25+{int(reroll_cost)}，优先攒满息"
        elif rerolls_used >= max(1, int(max_rerolls)):
            blk_why = f"已达刷新上限({rerolls_used}/{max(1, int(max_rerolls))})"
        else:
            blk_why = f"余钱{rem_clues}<刷新费{int(reroll_cost)}+保留{min_after_reroll}"
        diag = f"{diag}, 刷被拦:{blk_why}" if diag else f"刷被拦:{blk_why}"
        log.info("[红藤·AI] 刷新建议已拦截：%s", blk_why)
    elif (
        not want_reroll
        and reason
        and re.search(r"(刷新|刷店)", reason)
        and not re.search(r"(不刷|别刷|无需刷|不够刷|无法刷|不足刷|无法购买或刷|暂不刷|放弃刷|避免刷|未刷|禁刷)", reason)
    ):
        diag = f"{diag}, 理由提刷新但JSON=false" if diag else "理由提刷新但JSON=false"
        log.info("[红藤·AI] 提示：商店理由提及刷新但 JSON should_reroll=false：%s", reason)

    directive = _parse_directive(raw.get("strategy"))
    # 清理 AI 幻觉填写的 hold_ranks（在场无留手触发型知情者时，严禁无故锁死手牌妨碍弃牌！）
    has_hold_inf = any(
        e.condition_tag in ("held_rank", "held_face")
        or e.hold_trigger_mult > 1.0
        or any(kw in e.raw_text for kw in ("留在手牌", "手牌之中", "手牌中", "蛰伏", "挟持"))
        for e in sim_owned_infs
    )
    if directive.hold_ranks and not has_hold_inf:
        directive = StrategyDirective(
            archetype=directive.archetype,
            target_hands=directive.target_hands,
            target_suit=directive.target_suit,
            prefer_ranks=directive.prefer_ranks,
            hold_ranks=(),
            prefer_zero_discard=directive.prefer_zero_discard,
            wax_priority=directive.wax_priority,
            preferred_order=directive.preferred_order,
            notes=directive.notes,
        )
    # 流派互斥纠偏：持有四花色乘算核（如博爱）且无同花乘算核时，严禁指令导向单花色同花
    has_four_suits_core = any(e.condition_tag == "all_four_suits" and e.mult_cred > 1.0 for e in sim_owned_infs)
    has_flush_core = any(e.required_hand == "flush" and e.mult_cred > 1.0 for e in sim_owned_infs)
    if has_four_suits_core and not has_flush_core and directive.is_active:
        cleaned_hands = tuple(h for h in directive.target_hands if h not in ("flush", "straight_flush", "flush_house", "flush_five"))
        if cleaned_hands != directive.target_hands or directive.target_suit is not None:
            fallback_hands = cleaned_hands or ("straight", "full_house", "two_pair")
            directive = StrategyDirective(
                archetype=directive.archetype,
                target_hands=fallback_hands[:3],
                target_suit=None,
                prefer_ranks=directive.prefer_ranks,
                hold_ranks=directive.hold_ranks,
                prefer_zero_discard=directive.prefer_zero_discard,
                wax_priority="" if directive.wax_priority == "suit_convert" else directive.wax_priority,
                preferred_order=directive.preferred_order,
                notes=directive.notes,
            )
    if not reason:
        if buy_slots:
            names = " → ".join(offer_by_slot[s].name for s in buy_slots)
            reason = f"AI 建议购入：{names}"
        elif can_reroll:
            reason = "AI 建议刷新商店寻找核心知情者"
        else:
            reason = "AI 建议保留线索直接进入下一回合"

    return AIShopPlan(
        sell_owned_slots=tuple(sell_slots),
        buy_slots=tuple(buy_slots),
        should_reroll=can_reroll,
        directive=directive,
        reason=reason,
        elapsed_ms=elapsed_ms,
        used_memories=used_memories,
        diag=diag,
    )


def plan_shop_with_ai(
    settings: AISettings,
    *,
    offers: Sequence[ShopOffer],
    clues: int,
    state: TableState,
    owned_informants: Sequence[InformantEffect],
    deck_suit_counts: Mapping[str, int] | None = None,
    difficulty: int = 1,
    est_round_power: int = 0,
    next_est_target: int = 0,
    urgent_power_gap: bool = False,
    observed_hand_scores: str = "",
    reroll_cost: int = 5,
    rerolls_used: int = 0,
    max_rerolls: int = 2,
    memory_store: RunMemoryStore | None = None,
    client: OpenAICompatClient | None = None,
) -> AIShopPlan | None:
    """调用 LLM 战略大脑制定商店买卖、换购与流派策略；任何异常自动返回 None 供无缝降级。"""
    cfg = settings.normalized()
    if not cfg.is_ready:
        return None

    # 1) 检索最多 3 局相似历史记忆
    memories: list[RunMemoryRecord] = []
    if cfg.memory_enabled and memory_store is not None:
        upgraded = [
            ht
            for ht, lvl in state.hand_levels.items()
            if lvl > 1 or state.hand_bonus_rumor.get(ht, 0) > 0 or state.hand_bonus_cred.get(ht, 0.0) > 0
        ]
        memories = memory_store.retrieve_similar(
            character_index=state.character_index,
            difficulty=difficulty,
            current_informants=[e.name for e in owned_informants if e.name],
            upgraded_hands=upgraded,
            limit=3,
        )

    # 2) 组装高信噪比紧凑结构化局面 JSON（显著降低输入 Token 与首字节延迟）
    upgraded_summary = {
        HAND_TYPE_NAMES_ZH.get(ht, ht): (
            f"Lv{int(state.hand_levels.get(ht, 1))}"
            f"{f'+{int(state.hand_bonus_rumor.get(ht, 0))}传' if state.hand_bonus_rumor.get(ht, 0) > 0 else ''}"
            f"{f'+{round(float(state.hand_bonus_cred.get(ht, 0.0)), 1):g}信' if state.hand_bonus_cred.get(ht, 0.0) > 0 else ''}"
        )
        for ht in HAND_TYPES_ORDER
        if state.hand_levels.get(ht, 1) > 1
        or state.hand_bonus_rumor.get(ht, 0) > 0
        or state.hand_bonus_cred.get(ht, 0.0) > 0
    }
    owned_payload = [
        f"{idx}:{eff.name or f'知情者{idx + 1}'}[{informant_role_tag(eff)}]{'[宿命禁卖]' if ('宿命' in eff.raw_text or '无法卖出' in eff.raw_text) else ''}({eff.raw_text[:55]})"
        for idx, eff in enumerate(owned_informants)
    ]
    kind_zh_map = {"informant": "知情者", "drink": "饮品", "wax": "火漆", "unknown": "未知"}
    offers_payload = []
    owned_req_hands_for_tag = {e.required_hand for e in owned_informants if e.required_hand}
    for o in offers:
        kind = o.kind if o.kind != "unknown" else classify_shop_offer_kind(o.name, o.text)
        price_tag = "已售罄" if o.sold_out else ("免费" if int(o.price) == 0 else f"{int(o.price)}线索")
        role_suffix = ""
        if kind == "informant" and not o.sold_out:
            role_suffix = f",{informant_role_tag(parse_informant_effect(o.name, o.text))}"
        elif kind == "drink" and not o.sold_out:
            d_ht, _, _ = parse_drink_upgrade(o.name, o.text)
            if d_ht is not None:
                d_name = HAND_TYPE_NAMES_ZH.get(d_ht, d_ht)
                if d_ht in HARD_UNRELIABLE_HANDS and d_ht not in owned_req_hands_for_tag:
                    role_suffix = f",升{d_name}·极难凑禁买"
                else:
                    role_suffix = f",升{d_name}"
        offers_payload.append(
            f"{int(o.slot_index)}[{kind}/{kind_zh_map.get(kind, kind)}{role_suffix},{price_tag}] {o.name}:{o.text[:68]}"
        )
    suit_payload = (
        " ".join(f"{SUIT_NAMES_ZH.get(s, s)}{int(deck_suit_counts.get(s, 0))}" for s in SUITS)
        if deck_suit_counts
        else ""
    )

    power_str = f"估{int(est_round_power)}/下关{int(next_est_target)}{'!' if urgent_power_gap else ''}"
    if observed_hand_scores:
        power_str = f"{power_str} {observed_hand_scores}"

    xmult_eff = effective_xmult_score(owned_informants)
    interest_cap = 0 if int(state.character_index) == 4 else 25
    free_clues = max(0, int(clues) - interest_cap)
    target_xmult = 2.5 if (int(state.character_index) == 2 and int(state.informants_cap) >= 6) else 2.0
    locked_full_slots = (not bool(cfg.allow_auto_sell)) and int(state.informants_used) >= int(state.informants_cap)
    rem_inf_slots = max(0, int(state.informants_cap) - int(state.informants_used))
    no_sell_last_slots = (
        (not bool(cfg.allow_auto_sell))
        and not locked_full_slots
        and int(state.informants_cap) >= 3
        and int(state.informants_used) >= max(1, int(state.informants_cap) - 2)
        and xmult_eff < target_xmult
    )
    economy_hint = ""
    late_lack_xmult = state.round_index >= max(7, int(round(state.total_rounds * 0.50))) and xmult_eff < target_xmult
    early_power_safe = (
        state.round_index <= 6
        and not urgent_power_gap
        and int(state.character_index) != 4
        and int(est_round_power) > 0
        and int(next_est_target) > 0
        and int(est_round_power) >= int(next_est_target * 1.25)
    )
    if locked_full_slots:
        extra_prefix = f"超额{free_clues}线索," if free_clues >= int(reroll_cost) else ""
        economy_hint = (
            f"{extra_prefix}allow_auto_sell=false且知情者已满槽({state.informants_used}/{state.informants_cap}),无法卖旧买新知情者!"
            "切勿把线索浪费在刷知情者上,优先购买主攻高上限牌型饮品与倍率火漆转化战力"
        )
    elif urgent_power_gap:
        economy_hint = f"战力危急!当前有效乘算{xmult_eff:g}张,立即破息买乘算核/主攻饮品或刷新找×可信度乘算(满槽卖非宿命白板/低分强加算)"
    elif late_lack_xmult and int(clues) >= int(reroll_cost) + 4:
        extra_tag = f"超额{free_clues}线索" if free_clues >= int(reroll_cost) else f"余{int(clues)}线索"
        economy_hint = f"已到后期R{state.round_index}/{state.total_rounds}却仅{xmult_eff:g}张有效乘算!{extra_tag}务必刷新并卖非宿命白板/低分强加算找第2张常驻×可信度乘算核"
    elif early_power_safe and int(clues) < 25:
        economy_hint = (
            f"早中期战力已稳过下关(估{int(est_round_power)}/下关{int(next_est_target)})且未达25满息(当前{int(clues)}/25)!"
            "优先攒满25线索吃每回合+5复利，仅遇高价值乘算核/强协同主攻饮品才买，严禁空刷把余额刷穿利息线!"
        )
    elif state.round_index >= 5 and xmult_eff < target_xmult and free_clues >= int(reroll_cost):
        economy_hint = f"有效乘算仅{xmult_eff:g}张!超额{free_clues}线索可免费买/刷不损满息"
    elif free_clues >= int(reroll_cost):
        economy_hint = f"超额{free_clues}线索可自由消费(主攻饮品/换更强核)或刷新不损满息"

    if no_sell_last_slots:
        slot_warn = (
            f"禁卖模式仅剩最后{rem_inf_slots}个珍贵空槽({state.informants_used}/{state.informants_cap})且有效乘算{xmult_eff:g}<{target_xmult:g}!"
            "绝不再买普通[白板]或纯[经济]卡(如白银生长)占死最后槽位,剩余空槽必须留给独立乘算核([乘算核]/[成长乘算])!"
        )
        economy_hint = f"{slot_warn} {economy_hint}".strip()

    # 提炼在场核心知情者的显式触发协同与互斥约束，防止 AI 选卡与定调流派自相矛盾
    synergy_notes: list[str] = []
    if any(e.condition_tag == "all_four_suits" for e in owned_informants):
        synergy_notes.append("持有四花色核(如博爱):主攻四花色顺子/三二互补/两对,严禁走单花色同花或买同花饮品")
    if any(e.parity == "even" for e in owned_informants):
        synergy_notes.append("持有偶数体系卡:优先选偶数相关卡与高上限牌型")
    elif any(e.parity == "odd" for e in owned_informants):
        synergy_notes.append("持有奇数体系卡:优先选奇数相关卡与高上限牌型")
    if any(e.face_only or (e.required_ranks and any(r in (11, 12, 13) for r in e.required_ranks)) for e in owned_informants):
        synergy_notes.append("持有人物/指定点数核:围绕核心点数构筑")
    req_hand_names = [
        HAND_TYPE_NAMES_ZH.get(e.required_hand, e.required_hand)
        for e in owned_informants
        if e.required_hand and (e.mult_cred > 1.0 or e.add_cred >= 8.0 or e.add_rumor >= 50)
    ]
    if req_hand_names:
        uniq_hn = list(dict.fromkeys(req_hand_names))[:2]
        synergy_notes.append(f"在场核心依赖牌型:{'/'.join(uniq_hn)},优先协同补强")

    user_payload: dict[str, Any] = {
        "character": CHARACTER_TRAITS_ZH.get(int(state.character_index), CHARACTER_TRAITS_ZH[0]),
        "difficulty": int(difficulty),
        "round": f"{state.round_index}/{state.total_rounds}",
        "phase": _stage_label(state.round_index, state.total_rounds, urgent_power_gap),
        "clues": int(clues),
        "reroll": f"{int(reroll_cost)}线索({int(rerolls_used)}/{int(max_rerolls)})",
        "slots": {"informants": f"{state.informants_used}/{state.informants_cap}", "wax": f"{state.wax_used}/{state.wax_cap}"},
        "allow_auto_sell": bool(cfg.allow_auto_sell),
        "xmult_count": xmult_eff,
        "power": power_str,
        "owned_informants": owned_payload,
        "shop_offers": offers_payload,
    }
    if economy_hint:
        user_payload["economy_hint"] = economy_hint
    if synergy_notes:
        user_payload["synergy_hint"] = "; ".join(synergy_notes)
    if upgraded_summary:
        user_payload["upgraded_hands"] = upgraded_summary
    if suit_payload:
        user_payload["deck_suits"] = suit_payload
    hist_prompt = format_memories_for_prompt(memories)
    if hist_prompt:
        user_payload["similar_history_runs"] = hist_prompt

    cli = client or OpenAICompatClient(cfg)
    try:
        raw, elapsed_ms = cli.chat_json(
            system_prompt=_SHOP_SYSTEM_PROMPT,
            user_payload=user_payload,
            temperature=0.2,
            max_tokens=4096,
        )
        return _validate_shop_plan(
            raw,
            offers=offers,
            clues=clues,
            state=state,
            owned_informants=owned_informants,
            allow_auto_sell=cfg.allow_auto_sell,
            reroll_cost=reroll_cost,
            rerolls_used=rerolls_used,
            max_rerolls=max_rerolls,
            elapsed_ms=elapsed_ms,
            used_memories=len(memories),
            diag=cli.format_usage_diag(),
            urgent_reroll=bool(urgent_power_gap or late_lack_xmult),
            est_round_power=int(est_round_power),
            next_est_target=int(next_est_target),
        )
    except Exception as exc:
        log.warning("[红藤·AI] 商店战略大脑调用失败，自动降级回本地规则：%s", exc)
        return None


# ---------- 2. 复杂知情者词条“一次性编译” + 本地缓存 ----------

_EFFECT_SYSTEM_PROMPT = """你是扑克构筑游戏「红藤秘弈」的词条规则编译器。
请将给定的中文知情者描述，编译为本地算牌引擎可直接执行的严格 JSON 结构。

要求：
1. 若词条核心是「留在手牌中的某点数/人头牌触发倍率」（例如留手 K 触发 ×1.5），请设 condition_tag="held_rank" 或 "held_face"，并填写 hold_trigger_ranks 与 hold_trigger_mult；
2. 若词条核心是「剩余弃牌为 0 时触发」，设 condition_tag="zero_discards"；
3. 若词条核心是「最后 1 次出牌触发」，设 condition_tag="last_play"；
4. 若词条核心是「打出包含全部四种花色触发」，设 condition_tag="all_four_suits"；
5. 若词条是常规明确可触发增益，设 condition_tag="always"；若为成长叠层但文本已有当前累计值，提取当前值并设 "scaling"；
6. 若词条完全不可在出牌前量化（如纯经济产线索、纯随机自毁），设 condition_tag="unmodeled" 且增益填 0/1.0。

仅输出单个 JSON 对象：
{
  "condition_tag": "always | zero_discards | last_play | all_four_suits | held_rank | held_face | scaling | unmodeled",
  "add_rumor": 整数 0..500,
  "add_cred": 浮点数 0..80,
  "mult_cred": 浮点数 1.0..10.0,
  "trigger_scope": "hand | per_card",
  "required_hand": "flush/full_house/straight/two_pair/one_pair/three_of_a_kind/four_of_a_kind/straight_flush/high_card 或 null",
  "required_suit": "star/moon/feather/rose 或 null",
  "required_ranks": [2..14 整数数组],
  "face_only": true 或 false,
  "hold_trigger_ranks": [2..14 整数数组],
  "hold_trigger_mult": 浮点数 1.0..4.0
}"""


_CURRENT_VALUE_RE = re.compile(r"(当前|目前|已有|已累计)([^。；\n]{0,24})")
_RARITY_PREFIX_RE = re.compile(r"^(?:普通|罕见|稀有|至高|史诗|传说)[·•\s:：]*")


def _clean_effect_raw_text(raw_text: str) -> str:
    return _RARITY_PREFIX_RE.sub("", str(raw_text or "").strip())


def _is_effective_compiled(compiled: Mapping[str, Any] | None) -> bool:
    """判断一条编译结果是否包含明确可量化的有效增益（用于阻止残缺 OCR 文本覆盖已有有效缓存）。"""
    if not isinstance(compiled, Mapping):
        return False
    tag = str(compiled.get("condition_tag") or "").strip()
    if tag not in _VALID_CONDITION_TAGS or tag == "unmodeled":
        return False
    try:
        add_r = int(round(float(compiled.get("add_rumor") or 0)))
    except Exception:
        add_r = 0
    try:
        add_c = float(compiled.get("add_cred") or 0.0)
    except Exception:
        add_c = 0.0
    try:
        mult_c = float(compiled.get("mult_cred") or 1.0)
    except Exception:
        mult_c = 1.0
    try:
        hold_m = float(compiled.get("hold_trigger_mult") or 1.0)
    except Exception:
        hold_m = 1.0
    return add_r > 0 or add_c > 0.0 or mult_c > 1.0 or hold_m > 1.0


def _effect_cache_key(name: str, raw_text: str) -> str:
    clean_text = _clean_effect_raw_text(raw_text)
    norm = re.sub(r"\s+", "", f"{name or ''}|{clean_text}")
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]


def _effect_template_cache_key(name: str, raw_text: str) -> str | None:
    """对含「当前/目前/已有/已累计」成长动态数值的词条做去噪与数字归一化，避免同一成长卡在商店与牌桌间重复编译。"""
    clean_name = re.sub(r"[\s·•\-_—:：,，.。!！?？()（）【】\[\]\"'“”]+", "", str(name or ""))
    clean_text = _clean_effect_raw_text(raw_text)
    norm = re.sub(r"[\s,，.。!！?？;；:：·•\"'“”]+", "", f"{clean_name}|{clean_text}")
    if not _CURRENT_VALUE_RE.search(norm):
        return None
    tmpl = _CURRENT_VALUE_RE.sub(
        lambda m: m.group(1) + re.sub(r"\d+(?:\.\d+)?", "{N}", m.group(2)),
        norm,
    )
    return "t_" + hashlib.sha1(tmpl.encode("utf-8")).hexdigest()[:16]


def _effect_name_cache_key(name: str, raw_text: str) -> str | None:
    """按规范化卡名生成二级缓存键（覆盖固定词条与成长卡兜底），避免商店 OCR 与牌桌弹窗差异导致重编或退化。"""
    clean_name = re.sub(r"[\s·•\-_—:：,，.。!！?？()（）【】\[\]\"'“”]+", "", str(name or ""))
    if len(clean_name) < 2 or not str(raw_text or "").strip():
        return None
    return "name_" + hashlib.sha1(clean_name.encode("utf-8")).hexdigest()[:16]


def _refresh_scaling_live_values(compiled: Mapping[str, Any], raw_text: str) -> dict[str, Any]:
    """命中成长卡模板缓存时，从实时原文的「当前/目前/已有」段落动态提取最新数值覆盖旧值（含回落至 0 / ×1.00），0 费用精准更新倍率。"""
    out = dict(compiled)
    norm = re.sub(r"\s+", "", str(raw_text or ""))
    norm = norm.replace("＋", "+").replace("×", "x").replace("✕", "x").replace("X", "x").replace("*", "x")
    m_cur = _CURRENT_VALUE_RE.search(norm)
    if m_cur is None:
        return out
    seg = m_cur.group(0)

    add_r = 0
    found_r = False
    for m in re.finditer(r"\+(\d+(?:\.\d+)?)\s*(?:传闻|筹码|点数)", seg):
        add_r += int(round(float(m.group(1))))
        found_r = True
    if not found_r:
        for m in re.finditer(r"(?:传闻|筹码)\+(\d+(?:\.\d+)?)", seg):
            add_r += int(round(float(m.group(1))))
            found_r = True

    add_c = 0.0
    found_c = False
    for m in re.finditer(r"\+(\d+(?:\.\d+)?)\s*(?:可信度|可信|倍率)", seg):
        add_c += float(m.group(1))
        found_c = True
    if not found_c:
        for m in re.finditer(r"(?:可信度|可信|倍率)\+(\d+(?:\.\d+)?)", seg):
            add_c += float(m.group(1))
            found_c = True

    mult_c = 1.0
    found_m = False
    for m in re.finditer(r"x(\d+(?:\.\d+)?)\s*(?:可信度|可信|倍率)?", seg):
        v = float(m.group(1))
        if 1.0 <= v <= 15.0:
            mult_c *= v
            found_m = True
    if not found_m:
        for m in re.finditer(r"(?:可信度|可信|倍率)x(\d+(?:\.\d+)?)", seg):
            v = float(m.group(1))
            if 1.0 <= v <= 15.0:
                mult_c *= v
                found_m = True

    if found_r:
        out["add_rumor"] = add_r
    if found_c:
        out["add_cred"] = add_c
    if found_m:
        out["mult_cred"] = mult_c
    # 若成长卡初始（×1.00 / +0）首次入库时被保守标为 unmodeled，后续成长出正增益时自动激活为 scaling
    if out.get("condition_tag") == "unmodeled" and (
        (found_r and add_r > 0) or (found_c and add_c > 0.0) or (found_m and mult_c > 1.0)
    ):
        out["condition_tag"] = "scaling"
    return out


class InformantEffectCache:
    """本地持久化的未知知情者词条编译缓存（线程安全、原子落盘、支持成长卡数值模板归一化，命中 0 延迟 0 费用）。"""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or DEFAULT_EFFECT_CACHE_PATH
        self._data: dict[str, dict[str, Any]] | None = None
        self._lock = threading.RLock()

    def _ensure_loaded(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            if self._data is not None:
                return self._data
            try:
                if self.path.is_file():
                    raw = json.loads(self.path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        self._data = {str(k): v for k, v in raw.items() if isinstance(v, dict)}
                        return self._data
            except Exception:
                pass
            self._data = {}
            return self._data

    def get(self, name: str, raw_text: str) -> dict[str, Any] | None:
        with self._lock:
            data = self._ensure_loaded()
            tkey = _effect_template_cache_key(name, raw_text)
            nkey = _effect_name_cache_key(name, raw_text)
            name_hit = data.get(nkey) if nkey is not None else None
            name_effective = _is_effective_compiled(name_hit)

            def _maybe_refresh(hit: Mapping[str, Any]) -> dict[str, Any]:
                if tkey is not None or bool(hit.get("_is_scaling")):
                    return _refresh_scaling_live_values(hit, raw_text)
                return dict(hit)

            exact = data.get(_effect_cache_key(name, raw_text))
            if exact is not None:
                # 若精准键曾因残缺文本被写入 unmodeled，而同名键已有明确有效编译结果，优先采用有效结果
                if (not _is_effective_compiled(exact)) and name_effective and name_hit is not None:
                    return _maybe_refresh(name_hit)
                return _maybe_refresh(exact)

            if tkey is not None:
                tmpl_hit = data.get(tkey)
                if tmpl_hit is not None:
                    if (not _is_effective_compiled(tmpl_hit)) and name_effective and name_hit is not None:
                        return _refresh_scaling_live_values(name_hit, raw_text)
                    return _refresh_scaling_live_values(tmpl_hit, raw_text)

            if name_hit is not None:
                # 若上次仅由过短截断文本(<10字)编出 unmodeled，而本次拿到更完整文本(>=15字)，允许升级重编一次
                prev_len = int(name_hit.get("_src_len", 99) or 99)
                cur_len = len(re.sub(r"\s+", "", _clean_effect_raw_text(raw_text)))
                if not (name_hit.get("condition_tag") == "unmodeled" and prev_len < 10 and cur_len >= 15):
                    return _maybe_refresh(name_hit)
            return None

    def get_effective_by_name(self, name: str, raw_text: str) -> dict[str, Any] | None:
        """按规范化卡名获取已有有效编译结果（用于阻止同卡退化为 unmodeled +0）。"""
        with self._lock:
            nkey = _effect_name_cache_key(name, raw_text)
            if nkey is None:
                return None
            hit = self._ensure_loaded().get(nkey)
            if not _is_effective_compiled(hit) or hit is None:
                return None
            if _effect_template_cache_key(name, raw_text) is not None or bool(hit.get("_is_scaling")):
                return _refresh_scaling_live_values(hit, raw_text)
            return dict(hit)

    def put(self, name: str, raw_text: str, compiled: Mapping[str, Any]) -> None:
        with self._lock:
            data = self._ensure_loaded()
            val = dict(compiled)
            new_effective = _is_effective_compiled(val)
            ekey = _effect_cache_key(name, raw_text)
            tkey = _effect_template_cache_key(name, raw_text)
            nkey = _effect_name_cache_key(name, raw_text)
            existing_name = data.get(nkey) if nkey is not None else None
            has_existing_name_effective = _is_effective_compiled(existing_name)

            # 保护策略：若同名卡已有明确有效编译结果，拒绝用残缺文本产出的 unmodeled/+0 反向覆盖或写入污染条目
            if (not new_effective) and has_existing_name_effective:
                return

            if new_effective or not _is_effective_compiled(data.get(ekey)):
                data[ekey] = val
            if tkey is not None:
                if new_effective or not _is_effective_compiled(data.get(tkey)):
                    data[tkey] = val
            if nkey is not None:
                if new_effective or not has_existing_name_effective:
                    name_val = dict(val)
                    name_val["_src_len"] = len(re.sub(r"\s+", "", _clean_effect_raw_text(raw_text)))
                    if tkey is not None:
                        name_val["_is_scaling"] = True
                    data[nkey] = name_val
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                content = json.dumps(data, ensure_ascii=False, indent=2)
                tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
                tmp_path.write_text(content, encoding="utf-8")
                os.replace(tmp_path, self.path)
            except Exception as exc:
                log.warning("[红藤·AI] 写入词条缓存失败：%s", exc)


_STRICT_LOCAL_CONDITION_TAGS: frozenset[str] = frozenset({"all_four_suits", "last_play", "zero_discards"})


def _apply_compiled_effect(base: InformantEffect, compiled: Mapping[str, Any]) -> InformantEffect:
    tag = str(compiled.get("condition_tag") or "").strip()
    if tag not in _VALID_CONDITION_TAGS or tag == "unmodeled":
        return base
    # 字段纠偏保护：若本地正则已明确识别结构化条件（如四花色/末手/零弃牌），严禁旧缓存或 AI 误将其降级覆盖为 always！
    if base.condition_tag in _STRICT_LOCAL_CONDITION_TAGS and tag in ("always", ""):
        tag = base.condition_tag

    def _clamp_int(val: Any, lo: int, hi: int, default: int) -> int:
        try:
            return max(lo, min(hi, int(round(float(val)))))
        except Exception:
            return default

    def _clamp_float(val: Any, lo: float, hi: float, default: float) -> float:
        try:
            return max(lo, min(hi, float(val)))
        except Exception:
            return default

    def _clean_ranks(val: Any, fallback: tuple[int, ...]) -> tuple[int, ...]:
        if not isinstance(val, (list, tuple)):
            return fallback
        out = [int(x) for x in val if isinstance(x, (int, float)) and 2 <= int(x) <= 14]
        return tuple(sorted(set(out))) if out else fallback

    req_hand = compiled.get("required_hand")
    req_hand_clean = str(req_hand).strip() if isinstance(req_hand, str) and str(req_hand).strip() in HAND_TYPES_ORDER else base.required_hand
    req_suit = compiled.get("required_suit")
    req_suit_clean = str(req_suit).strip() if isinstance(req_suit, str) and str(req_suit).strip() in SUITS else base.required_suit
    scope = str(compiled.get("trigger_scope") or base.trigger_scope).strip()
    if scope not in ("hand", "per_card"):
        scope = base.trigger_scope

    add_rumor = _clamp_int(compiled.get("add_rumor"), 0, 500, base.add_rumor)
    add_cred = _clamp_float(compiled.get("add_cred"), 0.0, 80.0, base.add_cred)
    mult_cred = _clamp_float(compiled.get("mult_cred"), 1.0, 10.0, base.mult_cred)
    hold_mult = _clamp_float(compiled.get("hold_trigger_mult"), 1.0, 4.0, 1.0)
    hold_ranks = _clean_ranks(compiled.get("hold_trigger_ranks"), ())
    req_ranks = _clean_ranks(compiled.get("required_ranks"), base.required_ranks)
    face_only = bool(compiled.get("face_only", base.face_only))

    # 没有任何可量化增益时：
    # - 成长叠层卡（tag=="scaling"，如刚入手初始 ×1.00 的蛰伏者）直接以 0/1.0 激活为 scaling，
    #   避免回退到含噪点数值的 base 且误打印 unmodeled；
    # - 其余非成长卡保持保守不误激活。
    if add_rumor == 0 and add_cred <= 0.0 and mult_cred <= 1.0 and hold_mult <= 1.0:
        if tag == "scaling":
            return InformantEffect(
                name=base.name,
                raw_text=base.raw_text,
                add_rumor=0,
                add_cred=0.0,
                mult_cred=1.0,
                required_hand=req_hand_clean,
                excluded_hand=base.excluded_hand,
                required_suit=req_suit_clean,
                required_ranks=req_ranks,
                parity=base.parity,
                face_only=face_only,
                trigger_scope=scope,
                max_cards=base.max_cards,
                conditional_uncertain=False,
                condition_tag="scaling",
                hold_trigger_ranks=hold_ranks,
                hold_trigger_mult=1.0,
            )
        return base

    return InformantEffect(
        name=base.name,
        raw_text=base.raw_text,
        add_rumor=add_rumor,
        add_cred=add_cred,
        mult_cred=mult_cred,
        required_hand=req_hand_clean,
        excluded_hand=base.excluded_hand,
        required_suit=req_suit_clean,
        required_ranks=req_ranks,
        parity=base.parity,
        face_only=face_only,
        trigger_scope=scope,
        max_cards=base.max_cards,
        conditional_uncertain=False,
        condition_tag=tag,
        hold_trigger_ranks=hold_ranks,
        hold_trigger_mult=hold_mult,
    )


def enhance_informant_effect_with_ai(
    effect: InformantEffect,
    settings: AISettings,
    *,
    cache: InformantEffectCache | None = None,
    client: OpenAICompatClient | None = None,
) -> InformantEffect:
    """对正则标记为 conditional_uncertain（或 OCR 截断未识别到数值）的知情者复用缓存/调用 AI 编译，消除算牌盲区。"""
    if not effect.raw_text.strip():
        return effect

    eff_cache = cache or InformantEffectCache()
    # 若本地正则未提取到任何有效数值（如牌桌弹窗 OCR 截断），先尝试命中同名有效缓存恢复（绝不发网络请求）
    if not effect.conditional_uncertain:
        if not effect.is_recognized:
            fallback_eff = eff_cache.get_effective_by_name(effect.name, effect.raw_text)
            if fallback_eff is not None:
                return _apply_compiled_effect(effect, fallback_eff)
        return effect

    cached = eff_cache.get(effect.name, effect.raw_text)
    if cached is not None:
        return _apply_compiled_effect(effect, cached)

    cfg = settings.normalized()
    if not (cfg.is_ready and cfg.parse_effects):
        return effect

    cli = client or OpenAICompatClient(cfg)
    try:
        raw, elapsed_ms = cli.chat_json(
            system_prompt=_EFFECT_SYSTEM_PROMPT,
            user_payload={"name": effect.name, "text": effect.raw_text},
            temperature=0.1,
            max_tokens=3072,
        )
        # 若残缺文本编出 unmodeled/+0 但缓存中已有同名有效结果，优先保留既有有效编译结果
        if not _is_effective_compiled(raw):
            prev_effective = eff_cache.get_effective_by_name(effect.name, effect.raw_text)
            if prev_effective is not None:
                return _apply_compiled_effect(effect, prev_effective)
        eff_cache.put(effect.name, effect.raw_text, raw)
        enhanced = _apply_compiled_effect(effect, raw)
        log.info(
            "[红藤·AI] 编译复杂知情者「%s」完成 (%.0fms) -> tag=%s +%d传闻 +%.1f可信度 ×%.2f (留手×%.2f)",
            effect.name or "未知",
            elapsed_ms,
            enhanced.condition_tag or "unmodeled",
            enhanced.add_rumor,
            enhanced.add_cred,
            enhanced.mult_cred,
            enhanced.hold_trigger_mult,
        )
        return enhanced
    except Exception as exc:
        log.warning("[红藤·AI] 词条编译失败，保留保守规则（%s）：%s", effect.name, exc)
        return effect


# ---------- 3. 牌桌 AI 决策大脑（支持「全程常规出牌」与「生死局复核」，直通完整记牌器） ----------

_TABLE_ACTION_SYSTEM_PROMPT = """你是「红藤秘弈」（类 Balatro 扑克构筑）牌桌决策专家。请直接决策，严禁长篇推理，仅输出单个精简 JSON。

输入格式：
- hand 每项为 "0-based下标:牌面[留手/强化]"（如 "0:✦A"、"3:✿2[留手]"）；
- deck_tracker 含记牌器总余量/四花色余量/各点数余量；
- top_play_options 为本地已算好的最高分出牌候选（格式 "[下标...] 牌型=分数"），local_recommendation 为本地推荐。

决策要点：
1. 优先参考 top_play_options（已按不同牌型去重列出最优打法）与 observed_scores（本局实测均分）：
   - **计分铁律**：仅参与构成牌型的计分牌才会触发单牌/点数知情者！打成对A时附带的K/Q只是不计分垫牌，绝不会触发「加冕/人物牌」倍率，反而白白丢掉K/Q！除非无弃牌需顺手滤掉废牌，切勿把高价值K/Q或主攻花色当成垫牌扔掉！
   - 注意区分「靠K/Q触发乘算拉高的爆发成对」与「无乘算的普通成对」：普通低点成对（如66/88/AA）远达不到爆发均分，优先打两对/三二互补/同花等真正高分牌型，或弃杂牌凑主攻高倍牌型！
   - 若某成型牌型在 observed_scores 中实测均分远高于理论分且≥均需/手，果断直接打出，切勿拆掉已成型的实测高分牌型！
   - 对照 score 里的「均需/手」达标线：若 discards_left>0 且当前最高出牌明显低于均需/手（如<65%），优先弃杂牌保核心对子/花色冲高倍牌型，别浪费出牌打低分小对子！
   - 结合记牌器剩余花色与点数余量，严格配合知情者条件（留手触发倍率/零弃牌触发/火漆保护牌）。
2. 硬规则：
   - indices 必须是 0..手牌数-1 的不重复整数数组，长度 1..5；
   - discards_left == 0 时 action 必须为 "play"；
   - 严禁虚构越界下标。

严格输出JSON：
{"action":"play"或"discard","indices":[0,1,...],"reason":"<=40字中文理由"}"""


@dataclass(frozen=True)
class AITableOverride:
    """经过硬校验的牌桌 AI 出牌/弃牌决策指令。"""

    action: str  # "play" | "discard"
    indices: tuple[int, ...]
    reason: str
    elapsed_ms: float = 0.0
    diag: str = ""


def _optimize_play_indices_same_ranks(
    hand: Sequence[Card],
    indices: Sequence[int],
    state: TableState,
    owned_informants: Sequence[InformantEffect],
) -> tuple[int, ...]:
    """保持 AI 选定的牌型与点数多重集完全不变，仅优化同点数牌的花色选择。

    典型收益：手牌为 [✦8 ☾6 ✿6 ✦6 ✦5 ☾4 ✿4 ❦4] 且在场有四花色乘算核「博爱」时，
    若 AI 误挑了仅 3 花色的 66644（漏掉 ❦4），自动替换为 4 花色 66644 触发乘算核翻倍得分。
    """
    base_idxs = tuple(sorted(indices))
    if not base_idxs or len(base_idxs) > 5 or len(hand) <= len(base_idxs):
        return base_idxs
    infs = owned_informants or None
    base_cards = [hand[i] for i in base_idxs]
    base_bd = score_hand(base_cards, state, informants=infs)
    base_rank_sig = tuple(sorted((c.rank, c.is_stone) for c in base_cards))

    best_idxs = base_idxs
    best_score = int(base_bd.total_score)
    for comb in itertools.combinations(range(len(hand)), len(base_idxs)):
        if comb == base_idxs:
            continue
        cand_cards = [hand[i] for i in comb]
        if tuple(sorted((c.rank, c.is_stone) for c in cand_cards)) != base_rank_sig:
            continue
        cand_bd = score_hand(cand_cards, state, informants=infs)
        if cand_bd.hand_type != base_bd.hand_type:
            continue
        cand_score = int(cand_bd.total_score)
        if cand_score > best_score:
            best_score = cand_score
            best_idxs = comb

    if best_idxs != base_idxs:
        log.info(
            "[红藤·AI] 同点数花色自动升级：%s -> %s（理论分 %d -> %d，保留牌型 %s）",
            [hand[i].label for i in base_idxs],
            [hand[i].label for i in best_idxs],
            int(base_bd.total_score),
            best_score,
            base_bd.hand_name,
        )
    return best_idxs


def decide_table_action_with_ai(
    settings: AISettings,
    *,
    hand: Sequence[Card],
    state: TableState,
    owned_informants: Sequence[InformantEffect],
    deck_suit_counts: Mapping[str, int],
    deck_rank_counts: Mapping[int, int] | None = None,
    deck_remaining: int | None = None,
    local_action: str,
    local_indices: Sequence[int],
    local_est_score: int,
    local_reason: str,
    top_play_options: Sequence[Mapping[str, Any]] = (),
    protected_play_indices: Sequence[int] = (),
    hold_indices: Sequence[int] = (),
    observed_hand_scores: str = "",
    directive: StrategyDirective | None = None,
    client: OpenAICompatClient | None = None,
) -> AITableOverride | None:
    """结合完整记牌器（总余量 + 四花色 + 全点数）与本地 Top-3 精确算分，由 AI 决策牌桌出牌/弃牌；失败自动返回 None。"""
    cfg = settings.normalized()
    if not (cfg.is_ready and cfg.table_mode != "off") or not hand:
        return None

    prot_set = set(protected_play_indices)
    hold_set = set(hold_indices)
    # 紧凑手牌表达：每张牌 1 个短串（如 "0:✦A" / "1:✿2[留手]"），较展开对象省 ~75% 输入 Token
    hand_payload: list[str] = []
    for i, c in enumerate(hand):
        tag = "[留手]" if (i in hold_set or c.hold_mult > 1.0) else ("[强化]" if i in prot_set else "")
        hand_payload.append(f"{i}:{c.label}{tag}")

    rem_total = int(deck_remaining) if deck_remaining is not None else sum(int(v) for v in deck_suit_counts.values())
    deck_tracker_payload: dict[str, Any] = {
        "remaining_total": rem_total,
        "suits_remaining": {SUIT_NAMES_ZH.get(s, s): int(deck_suit_counts.get(s, 0)) for s in SUITS},
    }
    if deck_rank_counts:
        deck_tracker_payload["ranks_remaining"] = {
            rank_label(r): int(cnt)
            for r, cnt in sorted(deck_rank_counts.items(), reverse=True)
            if int(cnt) > 0
        }

    upgraded_hands_payload = {
        HAND_TYPE_NAMES_ZH.get(ht, ht): int(state.hand_levels.get(ht, 1))
        for ht in HAND_TYPES_ORDER
        if state.hand_levels.get(ht, 1) > 1
        or state.hand_bonus_rumor.get(ht, 0) > 0
        or state.hand_bonus_cred.get(ht, 0.0) > 0
    }

    compact_top_options: list[str] = []
    for opt in list(top_play_options)[:4]:
        idxs_o = opt.get("indices") or []
        hand_o = opt.get("hand") or ""
        score_o = opt.get("score") or 0
        compact_top_options.append(f"{list(idxs_o)} {hand_o}={int(score_o)}")

    plays_rem = max(1, int(state.plays_left))
    gap_val = max(0, int(state.score_gap))
    need_per_play = (gap_val + plays_rem - 1) // plays_rem if gap_val > 0 else 0
    score_str = (
        f"{int(state.my_score)}/{int(state.target_score)}(差{gap_val},均需{need_per_play}/手)"
        if gap_val > 0
        else f"{int(state.my_score)}/{int(state.target_score)}"
    )

    user_payload: dict[str, Any] = {
        "character": CHARACTER_TRAITS_ZH.get(int(state.character_index), CHARACTER_TRAITS_ZH[0]),
        "round": f"{state.round_index}/{state.total_rounds}",
        "score": score_str,
        "plays_left": int(state.plays_left),
        "discards_left": int(state.discards_left),
        "hand": hand_payload,
        "deck_tracker": deck_tracker_payload,
        "informants": [f"{e.name}:{e.raw_text[:52]}" for e in owned_informants],
        "local_recommendation": f"{local_action} {list(local_indices)} 估{int(local_est_score)} ({local_reason[:44]})",
    }
    if upgraded_hands_payload:
        user_payload["upgraded_hands"] = upgraded_hands_payload
    if compact_top_options:
        user_payload["top_play_options"] = compact_top_options
    if observed_hand_scores:
        user_payload["observed_scores"] = str(observed_hand_scores)[:96]
    if directive is not None and directive.is_active:
        strat_parts = [directive.archetype] if directive.archetype else []
        if directive.target_hands:
            strat_parts.append("牌型:" + "/".join(directive.target_hands))
        if directive.target_suit:
            strat_parts.append("花色:" + directive.target_suit)
        if directive.prefer_ranks:
            strat_parts.append("优先:" + ",".join(rank_label(r) for r in directive.prefer_ranks))
        if directive.hold_ranks:
            strat_parts.append("留手:" + ",".join(rank_label(r) for r in directive.hold_ranks))
        user_payload["strategy"] = " ".join(strat_parts)

    cli = client or OpenAICompatClient(cfg)
    try:
        raw, elapsed_ms = cli.chat_json(
            system_prompt=_TABLE_ACTION_SYSTEM_PROMPT,
            user_payload=user_payload,
            temperature=0.15,
            max_tokens=4096,
        )
    except Exception as exc:
        log.warning("[红藤·AI] 牌桌决策调用失败，沿用本地算牌结果：%s", exc)
        return None

    action = str(raw.get("action") or "").strip().lower()
    if action not in ("play", "discard"):
        return None
    if action == "discard" and state.discards_left <= 0:
        return None
    raw_idxs = raw.get("indices")
    if not isinstance(raw_idxs, (list, tuple)):
        return None
    cleaned: list[int] = []
    for x in raw_idxs:
        try:
            ix = int(x)
        except Exception:
            continue
        if 0 <= ix < len(hand) and ix not in cleaned:
            cleaned.append(ix)
    if not (1 <= len(cleaned) <= 5):
        return None

    reason = str(raw.get("reason") or "AI 牌桌决策建议").strip()[:100]
    final_indices = tuple(sorted(cleaned))
    if action == "play":
        try:
            final_indices = _optimize_play_indices_same_ranks(
                hand, final_indices, state, owned_informants
            )
        except Exception:
            return None

    return AITableOverride(
        action=action,
        indices=final_indices,
        reason=reason,
        elapsed_ms=elapsed_ms,
        diag=cli.format_usage_diag(),
    )


def review_critical_hand_with_ai(
    settings: AISettings,
    *,
    hand: Sequence[Card],
    state: TableState,
    owned_informants: Sequence[InformantEffect],
    deck_suit_counts: Mapping[str, int],
    local_action: str,
    local_indices: Sequence[int],
    local_est_score: int,
    local_reason: str,
    directive: StrategyDirective | None = None,
    client: OpenAICompatClient | None = None,
    deck_rank_counts: Mapping[int, int] | None = None,
    deck_remaining: int | None = None,
    top_play_options: Sequence[Mapping[str, Any]] = (),
) -> AITableOverride | None:
    """向后兼容别名：转发至 ``decide_table_action_with_ai``。"""
    return decide_table_action_with_ai(
        settings,
        hand=hand,
        state=state,
        owned_informants=owned_informants,
        deck_suit_counts=deck_suit_counts,
        deck_rank_counts=deck_rank_counts,
        deck_remaining=deck_remaining,
        local_action=local_action,
        local_indices=local_indices,
        local_est_score=local_est_score,
        local_reason=local_reason,
        top_play_options=top_play_options,
        directive=directive,
        client=client,
    )


# ---------- 4. 内置「测试商店」一键自检（验证 API 连通性与 JSON 规划质量） ----------

def run_shop_self_test(
    settings: AISettings,
    *,
    memory_store: RunMemoryStore | None = None,
    client: OpenAICompatClient | None = None,
) -> tuple[bool, str]:
    """使用内置典型红藤商店快照发一次测试请求，返回 ``(成功与否, 人类可读诊断摘要)``。"""
    cfg = settings.normalized()
    if not cfg.base_url:
        return False, "请先填写 Base URL（例如 DeepSeek / 通义千问 / 本地 Ollama）。"
    if not cfg.model:
        return False, "请先填写模型名称（例如 deepseek-chat / qwen-plus）。"
    if not cfg.api_key and not cfg.is_local_endpoint:
        return False, "外部 API 需要填写 API Key（本地 Ollama 127.0.0.1 可留空）。"

    # 强制启用开关构造临时配置以支持“先测试再保存勾选”
    test_cfg = AISettings(
        enabled=True,
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        model=cfg.model,
        timeout_s=cfg.timeout_s,
        allow_auto_sell=cfg.allow_auto_sell,
        memory_enabled=cfg.memory_enabled,
        parse_effects=cfg.parse_effects,
        table_rescue=cfg.table_rescue,
        table_mode=cfg.table_mode,
        reasoning_effort=cfg.reasoning_effort,
    )
    sample_owned = [
        parse_informant_effect("弯月密探", "每张弯月花色牌计分时+4可信度"),
        parse_informant_effect("街头小贩", "打出成对时+20传闻"),
    ]
    sample_offers = [
        ShopOffer(0, "星月裁决者", "打出同花时，×2.5可信度", price=8, kind="informant"),
        ShopOffer(1, "月光拉格汽水", "提升同花等级，+15传闻+3可信度", price=4, kind="drink"),
        ShopOffer(2, "月辉火漆", "将最多3张选定牌转换为弯月花色", price=5, kind="wax"),
        ShopOffer(3, "杂货商", "打出散证时+10传闻", price=6, kind="informant"),
    ]
    sample_state = TableState(
        round_index=4,
        total_rounds=8,
        clues=18,
        informants_used=2,
        informants_cap=5,
        wax_used=0,
        wax_cap=2,
        character_index=6,
        informants=sample_owned,
    )

    # 直接调用客户端以便将精准错误透传给界面，避免静默吞错
    cli = client or OpenAICompatClient(test_cfg)
    try:
        memories = (
            memory_store.retrieve_similar(
                character_index=6,
                difficulty=2,
                current_informants=[e.name for e in sample_owned],
                upgraded_hands=["flush"],
                limit=3,
            )
            if (test_cfg.memory_enabled and memory_store is not None)
            else []
        )
        raw, elapsed_ms = cli.chat_json(
            system_prompt=_SHOP_SYSTEM_PROMPT,
            user_payload={
                "character": CHARACTER_TRAITS_ZH[6],
                "difficulty": 2,
                "round": "4/8",
                "phase": _stage_label(4, 8, False),
                "clues": 18,
                "reroll": "5线索(0/2)",
                "slots": {"informants": "2/5", "wax": "0/2"},
                "allow_auto_sell": test_cfg.allow_auto_sell,
                "power": "估1600/下关2400",
                "owned_informants": [f"{i}:{e.name}({e.raw_text})" for i, e in enumerate(sample_owned)],
                "deck_suits": "星0 月26 羽26 玫0",
                "shop_offers": [
                    f"{o.slot_index}[{o.kind}/{'知情者' if o.kind == 'informant' else ('饮品' if o.kind == 'drink' else '火漆')},{o.price}线索] {o.name}:{o.text}"
                    for o in sample_offers
                ],
                "similar_history_runs": format_memories_for_prompt(memories),
            },
            temperature=0.2,
            max_tokens=4096,
        )
        plan = _validate_shop_plan(
            raw,
            offers=sample_offers,
            clues=18,
            state=sample_state,
            owned_informants=sample_owned,
            allow_auto_sell=test_cfg.allow_auto_sell,
            reroll_cost=5,
            rerolls_used=0,
            max_rerolls=2,
            elapsed_ms=elapsed_ms,
            used_memories=len(memories),
        )
        if plan is None:
            return False, "接口已响应，但返回的商店决策未能通过安全校验。"
        bought = " → ".join(sample_offers[i].name for i in plan.buy_slots) if plan.buy_slots else "不购买"
        arch = plan.directive.archetype or "常规"
        usage_parts: list[str] = [f"推理:{test_cfg.reasoning_effort}"]
        if cli.last_attempts > 0:
            usage_parts.append(f"请求{cli.last_attempts}次")
        if cli.last_usage.get("prompt_tokens"):
            usage_parts.append(f"入{cli.last_usage['prompt_tokens']}")
        if cli.last_usage.get("completion_tokens"):
            usage_parts.append(f"出{cli.last_usage['completion_tokens']}")
        rtok = int(cli.last_usage.get("reasoning_tokens", 0) or 0)
        if rtok > 0:
            usage_parts.append(f"思考{rtok}tok")
        diag = f" | {'/'.join(usage_parts)}" if usage_parts else ""
        hint = ""
        if test_cfg.reasoning_effort == "none" and rtok > 200:
            hint = (
                f"\n⚠ 提示：当前模型/中转站仍输出了 {rtok} tok 思考（可能忽略关思考参数），"
                "建议切换无思考模型或将「牌桌出牌AI」设为「仅生死局/仅本地」立省 80%+ 费用。"
            )
        elif test_cfg.reasoning_effort in ("low", "minimal") and rtok > 1000:
            hint = (
                f"\n💡 提示：当前档位思考量仍较高（{rtok} tok），DeepSeek 等模型建议改为「关闭思考 (none)」后重测。"
            )
        return (
            True,
            f"测试商店通过（{plan.elapsed_ms:.0f}ms，参考 {plan.used_memories} 局记忆{diag}）\n"
            f"建议购入：{bought} | 刷新：{'是' if plan.should_reroll else '否'} | 流派：{arch}\n"
            f"AI 理由：{plan.reason}{hint}",
        )
    except Exception as exc:
        return False, f"测试商店失败：{exc}"
