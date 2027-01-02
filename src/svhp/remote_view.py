"""轻量只读手机远程查看服务（纯 Python 标准库 HTTP 服务，默认关闭、零自建服务器）。

设计原则与安全红线：
- 纯只读看板：仅允许查看当前进度、步骤状态、停止原因、预估精力与脱敏游戏画面，绝不提供远程操控或改配置接口；
- 仅放行本机、局域网（私有网段）与个人组网工具网段（100.64.0.0/10，如 Tailscale），直接拒绝公网来源 IP；
- 6 位随机配对码 + HttpOnly 会话 Cookie + 输错限流，电脑端可随时更换配对码或一键断开全部已连接手机；
- 传出的每一帧画面在内存中强制遮盖左下角 UID（x<0.28, y>0.92）与左上角 OSD（y<0.03），绝不落盘原始截图；
- 内置 2.5 秒帧缓存节流，不会干扰游戏或拖慢自动化识别。
"""

from __future__ import annotations

import functools
import hmac
import http.cookies
import ipaddress
import json
import logging
import secrets
import socket
import threading
import time
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import cv2
import numpy as np

from svhp import __version__
from svhp.diagnostics import sanitize_text
from svhp.notifier import redact_secret

log = logging.getLogger("svhp")

DEFAULT_REMOTE_VIEW_PORT = 17890
MIN_REMOTE_VIEW_PORT = 1024
MAX_REMOTE_VIEW_PORT = 65535
FRAME_CACHE_TTL_S = 2.5
LOW_BW_FRAME_CACHE_TTL_S = 5.0
LOW_BW_MAX_WIDTH = 640
LOW_BW_JPEG_QUALITY = 52
MAX_PAIR_FAILS = 5
PAIR_LOCKOUT_S = 60.0
COOKIE_NAME = "sr_rv_sid"

_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_ALLOWED_IPV4_NETS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("169.254.0.0/16"),
    _CGNAT_NET,
)
_ALLOWED_IPV6_NETS: tuple[ipaddress.IPv6Network, ...] = (
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)


@functools.lru_cache(maxsize=128)
def is_allowed_client_ip(ip_str: str) -> bool:
    """仅允许本机回环、标准局域网私有段与个人组网地址（如 Tailscale 100.64/10），拒绝公网访问。"""
    raw = str(ip_str or "").strip()
    if not raw:
        return False
    try:
        addr = ipaddress.ip_address(raw)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    if isinstance(addr, ipaddress.IPv4Address):
        return any(addr in net for net in _ALLOWED_IPV4_NETS)
    return any(addr in net for net in _ALLOWED_IPV6_NETS)


@dataclass(frozen=True)
class AccessEndpoint:
    """可供用户访问的局域网/组网地址条目。"""

    label: str
    url: str
    ip: str
    kind: str  # "lan" | "vpn" | "local"


def _detect_primary_lan_ip() -> str:
    """无发包探测本机默认出站网卡的局域网 IPv4 地址。"""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("192.0.2.1", 80))
        ip = sock.getsockname()[0]
        return ip if is_allowed_client_ip(ip) and not ip.startswith("127.") else ""
    except OSError:
        return ""
    finally:
        try:
            sock.close()
        except OSError:
            pass


def discover_access_urls(port: int, *, local_only: bool = False) -> list[AccessEndpoint]:
    """发现当前电脑可供手机访问的地址列表（按同 Wi-Fi 局域网 -> 异地组网 -> 本机预览排序）。"""
    p = int(port)
    endpoints: list[AccessEndpoint] = []
    seen_ips: set[str] = set()

    if not local_only:
        candidates: list[str] = []
        primary = _detect_primary_lan_ip()
        if primary:
            candidates.append(primary)
        try:
            for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
                ip = str(info[4][0])
                if ip not in candidates:
                    candidates.append(ip)
        except OSError:
            pass

        lan_list: list[AccessEndpoint] = []
        vpn_list: list[AccessEndpoint] = []
        for ip in candidates:
            if ip in seen_ips or ip.startswith("127.") or ip.startswith("169.254."):
                continue
            try:
                addr = ipaddress.ip_address(ip)
            except ValueError:
                continue
            if not isinstance(addr, ipaddress.IPv4Address):
                continue
            if addr in _CGNAT_NET:
                seen_ips.add(ip)
                vpn_list.append(
                    AccessEndpoint(
                        label="异地组网地址（Tailscale 等）",
                        url=f"http://{ip}:{p}",
                        ip=ip,
                        kind="vpn",
                    )
                )
            elif addr.is_private:
                seen_ips.add(ip)
                tag = "同 Wi-Fi 局域网地址（推荐）" if ip == primary else "局域网地址"
                lan_list.append(
                    AccessEndpoint(
                        label=tag,
                        url=f"http://{ip}:{p}",
                        ip=ip,
                        kind="lan",
                    )
                )
        endpoints.extend(lan_list)
        endpoints.extend(vpn_list)

    endpoints.append(
        AccessEndpoint(
            label="本机浏览器预览",
            url=f"http://127.0.0.1:{p}",
            ip="127.0.0.1",
            kind="local",
        )
    )
    return endpoints


@dataclass(frozen=True)
class RemoteViewSnapshot:
    """主窗口提供给手机远程查看页的纯 Python 只读状态快照（线程安全，不含任何 Qt 对象）。"""

    running: bool = False
    status_text: str = "就绪"
    task_label: str = "今日行程"
    elapsed_s: float = 0.0
    steps: tuple[dict[str, str], ...] = ()
    stamina_now: str = "待记录"
    stamina_full: str = "尚无记录"
    last_result: str = ""
    last_error_code: str = ""
    logs: tuple[str, ...] = ()

    def to_api_dict(self, *, frame_available: bool = True) -> dict[str, Any]:
        return {
            "app_version": __version__,
            "server_time": datetime.now().strftime("%H:%M:%S"),
            "running": bool(self.running),
            "status_text": sanitize_text(self.status_text),
            "task_label": sanitize_text(self.task_label),
            "elapsed_s": max(0, int(round(float(self.elapsed_s)))),
            "steps": [
                {
                    "name": sanitize_text(str(s.get("name") or "")),
                    "state": str(s.get("state") or "idle"),
                    "detail": sanitize_text(str(s.get("detail") or "")),
                }
                for s in self.steps
            ],
            "stamina_now": sanitize_text(self.stamina_now),
            "stamina_full": sanitize_text(self.stamina_full),
            "last_result": redact_secret(sanitize_text(self.last_result)),
            "last_error_code": str(self.last_error_code or ""),
            "logs": [redact_secret(sanitize_text(line)) for line in self.logs[-18:]],
            "frame_available": bool(frame_available),
        }


def prepare_remote_jpeg(
    image: np.ndarray,
    *,
    max_width: int = 960,
    quality: int = 75,
) -> bytes | None:
    """强制遮挡左下角 UID（加宽双保险）与左上角 OSD，缩放并编码为轻量 JPEG 字节。

    优化：当需要缩小时先 resize 再在新数组上原地遮挡，省去整张 1920x1080 原图深拷贝并避免缩小时边缘羽化。
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0 or image.ndim < 2:
        return None
    src_h, src_w = image.shape[:2]
    target_w = max(320, int(max_width))
    if src_w > target_w:
        scale = target_w / float(src_w)
        new_h = max(1, int(round(src_h * scale)))
        masked = cv2.resize(image, (target_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        masked = image.copy()

    h, w = masked.shape[:2]
    # 左上角 OSD（y < 0.03）与左下角加宽 UID 遮挡区（x < 0.28, y > 0.92，覆盖 diagnostics 的 0.25/0.95）
    osd_y1 = max(1, int(round(h * 0.03)))
    masked[:osd_y1, :] = 0
    uid_x1 = max(1, int(round(w * 0.28)))
    uid_y0 = min(h - 1, int(round(h * 0.92)))
    masked[uid_y0:, :uid_x1] = (18, 22, 34) if masked.ndim == 3 else 0

    q = max(40, min(92, int(quality)))
    ok, buf = cv2.imencode(".jpg", masked, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        return None
    return buf.tobytes()


def generate_pair_code() -> str:
    """生成 6 位数字随机配对码。"""
    return f"{secrets.randbelow(1_000_000):06d}"


# ---------- 轻量纯 Python 标准 QR Code 编码器（ISO/IEC 18004, Version 1~6, Byte 模式, ECC-M） ----------
# (version, size, total_data_cw, num_blocks, ecc_per_block, align_centers)
_QR_VER_TABLE_M: tuple[tuple[int, int, int, int, int, tuple[int, ...]], ...] = (
    (1, 21, 16, 1, 10, ()),
    (2, 25, 28, 1, 16, (6, 18)),
    (3, 29, 44, 1, 26, (6, 22)),
    (4, 33, 64, 2, 18, (6, 26)),
    (5, 37, 86, 2, 24, (6, 30)),
    (6, 41, 108, 4, 16, (6, 34)),
)


def _build_gf256_tables() -> tuple[tuple[int, ...], tuple[int, ...]]:
    exp = [0] * 512
    log_tbl = [0] * 256
    val = 1
    for i in range(255):
        exp[i] = val
        log_tbl[val] = i
        val <<= 1
        if val & 0x100:
            val ^= 0x11D
    for i in range(255, 512):
        exp[i] = exp[i - 255]
    return tuple(exp), tuple(log_tbl)


_GF_EXP, _GF_LOG = _build_gf256_tables()


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


@functools.lru_cache(maxsize=8)
def _rs_generator(degree: int) -> tuple[int, ...]:
    poly = [1]
    root = 1
    for _ in range(degree):
        nxt = [0] * (len(poly) + 1)
        for i, coef in enumerate(poly):
            nxt[i] ^= coef
            nxt[i + 1] ^= _gf_mul(coef, root)
        poly = nxt
        root = _gf_mul(root, 2)
    return tuple(poly)


def _rs_remainder(data: list[int], degree: int) -> list[int]:
    gen = _rs_generator(degree)
    rem = [0] * degree
    gf_exp = _GF_EXP
    gf_log = _GF_LOG
    for b in data:
        factor = b ^ rem[0]
        rem.pop(0)
        rem.append(0)
        if factor:
            log_f = gf_log[factor]
            for i in range(degree):
                g = gen[i + 1]
                if g:
                    rem[i] ^= gf_exp[gf_log[g] + log_f]
    return rem


def _qr_format_bits_m(mask_id: int) -> int:
    # ECC Level M -> 0b00
    data = (0b00 << 3) | (mask_id & 0x7)
    rem = data
    for _ in range(10):
        rem = (rem << 1) ^ (0x537 if (rem >> 9) & 1 else 0)
    return ((data << 10) | rem) ^ 0x5412


def _qr_mask_bit(mask_id: int, r: int, c: int) -> bool:
    if mask_id == 0:
        return (r + c) % 2 == 0
    if mask_id == 1:
        return r % 2 == 0
    if mask_id == 2:
        return c % 3 == 0
    if mask_id == 3:
        return (r + c) % 3 == 0
    if mask_id == 4:
        return ((r // 2) + (c // 3)) % 2 == 0
    if mask_id == 5:
        return ((r * c) % 2 + (r * c) % 3) == 0
    if mask_id == 6:
        return (((r * c) % 2 + (r * c) % 3) % 2) == 0
    return (((r + c) % 2 + (r * c) % 3) % 2) == 0


def _qr_penalty(grid: list[list[bool]]) -> int:
    n = len(grid)
    score = 0
    # 行/列连续同色
    for r in range(n):
        run = 1
        for c in range(1, n):
            if grid[r][c] == grid[r][c - 1]:
                run += 1
            else:
                if run >= 5:
                    score += run - 2
                run = 1
        if run >= 5:
            score += run - 2
    for c in range(n):
        run = 1
        for r in range(1, n):
            if grid[r][c] == grid[r - 1][c]:
                run += 1
            else:
                if run >= 5:
                    score += run - 2
                run = 1
        if run >= 5:
            score += run - 2
    # 2x2 同色块
    for r in range(n - 1):
        for c in range(n - 1):
            v = grid[r][c]
            if grid[r][c + 1] == v and grid[r + 1][c] == v and grid[r + 1][c + 1] == v:
                score += 3
    # 暗模块占比均衡
    dark = sum(1 for row in grid for cell in row if cell)
    pct = abs(dark * 100 // (n * n) - 50) // 5
    score += pct * 10
    return score


@functools.lru_cache(maxsize=32)
def _encode_qr_matrix_cached(text: str) -> tuple[tuple[bool, ...], ...]:
    """将短文本/URL（≤106 UTF-8 字节）离线编码并缓存为不可变 QR 矩阵。"""
    payload = text.encode("utf-8")
    chosen = None
    for spec in _QR_VER_TABLE_M:
        if len(payload) <= spec[2] - 2:
            chosen = spec
            break
    if chosen is None:
        raise ValueError(f"二维码内容过长（{len(payload)} 字节，上限 106 字节）")
    _ver, size, total_data_cw, num_blocks, ecc_per_block, align = chosen

    # 1. 构造 Byte 模式位流
    bits: list[int] = []

    def _push(val: int, width: int) -> None:
        for shift in range(width - 1, -1, -1):
            bits.append((val >> shift) & 1)

    _push(0b0100, 4)  # Byte mode
    _push(len(payload), 8)
    for b in payload:
        _push(b, 8)
    cap_bits = total_data_cw * 8
    _push(0, min(4, cap_bits - len(bits)))
    while len(bits) % 8 != 0:
        bits.append(0)

    data_cw: list[int] = []
    for i in range(0, len(bits), 8):
        byte_val = 0
        for bit in bits[i : i + 8]:
            byte_val = (byte_val << 1) | bit
        data_cw.append(byte_val)
    pad_bytes = (0xEC, 0x11)
    pi = 0
    while len(data_cw) < total_data_cw:
        data_cw.append(pad_bytes[pi & 1])
        pi += 1

    # 2. 分块计算 Reed-Solomon 纠错码并交织
    block_len = total_data_cw // num_blocks
    data_blocks = [data_cw[i * block_len : (i + 1) * block_len] for i in range(num_blocks)]
    ecc_blocks = [_rs_remainder(blk, ecc_per_block) for blk in data_blocks]
    codewords: list[int] = []
    for i in range(block_len):
        for blk in data_blocks:
            codewords.append(blk[i])
    for i in range(ecc_per_block):
        for eblk in ecc_blocks:
            codewords.append(eblk[i])

    # 3. 布置功能图案（定位符、分隔符、时序线、校准图案、暗点与格式占位）
    base = [[False] * size for _ in range(size)]
    is_func = [[False] * size for _ in range(size)]

    def _set_func(r: int, c: int, val: bool) -> None:
        if 0 <= r < size and 0 <= c < size:
            base[r][c] = val
            is_func[r][c] = True

    def _draw_finder(r0: int, c0: int) -> None:
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                rr, cc = r0 + dr, c0 + dc
                if 0 <= rr < size and 0 <= cc < size:
                    in_outer = 0 <= dr <= 6 and 0 <= dc <= 6
                    on_border = dr in (0, 6) or dc in (0, 6)
                    in_center = 2 <= dr <= 4 and 2 <= dc <= 4
                    _set_func(rr, cc, in_outer and (on_border or in_center))

    _draw_finder(0, 0)
    _draw_finder(0, size - 7)
    _draw_finder(size - 7, 0)

    for i in range(size):
        if not is_func[6][i]:
            _set_func(6, i, i % 2 == 0)
        if not is_func[i][6]:
            _set_func(i, 6, i % 2 == 0)

    for ar in align:
        for ac in align:
            if (ar == 6 and ac == 6) or (ar == 6 and ac == size - 7) or (ar == size - 7 and ac == 6):
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    dist = max(abs(dr), abs(dc))
                    _set_func(ar + dr, ac + dc, dist != 1)

    # 格式信息占位 + 固定暗模块
    for i in range(9):
        if i != 6:
            _set_func(8, i, False)
            _set_func(i, 8, False)
    for i in range(8):
        _set_func(8, size - 1 - i, False)
    for i in range(7):
        _set_func(size - 1 - i, 8, False)
    _set_func(size - 8, 8, True)

    # 4. 蛇形填入数据与纠错码位
    bit_stream: list[int] = []
    for cw in codewords:
        for shift in range(7, -1, -1):
            bit_stream.append((cw >> shift) & 1)

    bi = 0
    upward = True
    col = size - 1
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(size - 1, -1, -1) if upward else range(size)
        for r in rows:
            for dc in (0, -1):
                c = col + dc
                if not is_func[r][c]:
                    base[r][c] = bool(bit_stream[bi]) if bi < len(bit_stream) else False
                    bi += 1
        upward = not upward
        col -= 2

    # 5. 遍历 8 种掩膜，写入格式信息并挑选视觉最均衡的最佳掩膜
    best_grid: list[list[bool]] | None = None
    best_score = 10**9
    for mask_id in range(8):
        cand = [row[:] for row in base]
        for r in range(size):
            func_row = is_func[r]
            cand_row = cand[r]
            for c in range(size):
                if not func_row[c] and _qr_mask_bit(mask_id, r, c):
                    cand_row[c] = not cand_row[c]
        fmt = _qr_format_bits_m(mask_id)
        for i in range(6):
            cand[8][i] = bool((fmt >> (14 - i)) & 1)
        cand[8][7] = bool((fmt >> 8) & 1)
        cand[8][8] = bool((fmt >> 7) & 1)
        cand[7][8] = bool((fmt >> 6) & 1)
        for i in range(6):
            cand[5 - i][8] = bool((fmt >> (5 - i)) & 1)
        for i in range(7):
            cand[size - 1 - i][8] = bool((fmt >> (14 - i)) & 1)
        for i in range(8):
            cand[8][size - 8 + i] = bool((fmt >> (7 - i)) & 1)
        sc = _qr_penalty(cand)
        if sc < best_score:
            best_score = sc
            best_grid = cand
    assert best_grid is not None
    return tuple(tuple(row) for row in best_grid)


def encode_qr_matrix(text: str) -> list[list[bool]]:
    """将短文本/URL（≤106 UTF-8 字节）离线编码为标准 QR Code 布尔矩阵（True=黑块）。"""
    return [list(row) for row in _encode_qr_matrix_cached(str(text or ""))]


def render_qr_image(text: str, *, module_px: int = 6, border: int = 4) -> np.ndarray:
    """将文本离线渲染为高对比白底黑码 BGR 图像（可直接用 Qt QImage 或 OpenCV 使用）。"""
    mat = _encode_qr_matrix_cached(str(text or ""))
    b = max(2, int(border))
    m = max(2, int(module_px))
    grid = np.asarray(mat, dtype=np.bool_)
    padded = np.pad(grid, ((b, b), (b, b)), mode="constant", constant_values=False)
    expanded = np.repeat(np.repeat(padded, m, axis=0), m, axis=1)
    img = np.full((expanded.shape[0], expanded.shape[1], 3), 255, dtype=np.uint8)
    img[expanded] = (14, 18, 30)
    return img


def _classify_device_ua(ua: str) -> str:
    low = str(ua or "").lower()
    if "iphone" in low:
        return "iPhone"
    if "ipad" in low:
        return "iPad"
    if "android" in low:
        return "Android 手机"
    if "windows" in low:
        return "Windows 浏览器"
    if "macintosh" in low:
        return "Mac 浏览器"
    return "浏览器设备"


SnapshotProvider = Callable[[], RemoteViewSnapshot]
FrameProvider = Callable[[], tuple[np.ndarray | None, str]]


class RemoteViewServer:
    """线程安全的本地只读手机远程查看 HTTP 服务（默认关闭，随启随停）。"""

    def __init__(
        self,
        *,
        snapshot_provider: SnapshotProvider,
        frame_provider: FrameProvider | None = None,
        port: int = DEFAULT_REMOTE_VIEW_PORT,
        local_only: bool = False,
        frame_cache_ttl_s: float = FRAME_CACHE_TTL_S,
        low_bandwidth: bool = False,
        on_state_changed: Callable[[], None] | None = None,
    ) -> None:
        self._snapshot_provider = snapshot_provider
        self._frame_provider = frame_provider
        self._requested_port = self._clamp_port(port)
        self._bound_port: int = 0
        self._local_only = bool(local_only)
        self._base_frame_cache_ttl_s = max(0.2, float(frame_cache_ttl_s))
        self._low_bandwidth = bool(low_bandwidth)
        self._frame_cache_ttl_s = (
            max(self._base_frame_cache_ttl_s, LOW_BW_FRAME_CACHE_TTL_S)
            if self._low_bandwidth
            else self._base_frame_cache_ttl_s
        )
        self._on_state_changed = on_state_changed

        self._lock = threading.Lock()
        self._frame_fetch_lock = threading.Lock()
        self._pair_code: str = generate_pair_code()
        self._sessions: dict[str, dict[str, Any]] = {}  # sid -> {"device": str, "last_seen": float}
        self._fail_tracker: dict[str, tuple[int, float]] = {}  # ip -> (fail_count, lock_until)
        self._frame_cache_bytes: bytes | None = None
        self._frame_cache_ts: float = 0.0
        self._frame_cache_clock: str = ""
        self._frame_cache_reason: str = ""

        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @staticmethod
    def _clamp_port(port: int) -> int:
        try:
            p = int(port)
        except (TypeError, ValueError):
            return DEFAULT_REMOTE_VIEW_PORT
        return max(MIN_REMOTE_VIEW_PORT, min(MAX_REMOTE_VIEW_PORT, p))

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._httpd is not None

    @property
    def port(self) -> int:
        with self._lock:
            return self._bound_port or self._requested_port

    @property
    def pair_code(self) -> str:
        with self._lock:
            return self._pair_code

    @property
    def local_only(self) -> bool:
        with self._lock:
            return self._local_only

    @property
    def low_bandwidth(self) -> bool:
        with self._lock:
            return self._low_bandwidth

    def set_low_bandwidth(self, enabled: bool) -> None:
        """热切换手机远程看板省流压缩模式（5 秒帧缓存 + 640px 紧凑 JPEG，降低老 CPU 编码占用）。"""
        flag = bool(enabled)
        with self._lock:
            self._low_bandwidth = flag
            self._frame_cache_ttl_s = (
                max(self._base_frame_cache_ttl_s, LOW_BW_FRAME_CACHE_TTL_S)
                if flag
                else self._base_frame_cache_ttl_s
            )
            self._frame_cache_bytes = None
            self._frame_cache_ts = 0.0

    def connected_device_count(self) -> int:
        with self._lock:
            return len(self._sessions)

    def access_endpoints(self) -> list[AccessEndpoint]:
        return discover_access_urls(self.port, local_only=self.local_only)

    def regenerate_pair_code(self) -> str:
        with self._lock:
            self._pair_code = generate_pair_code()
            code = self._pair_code
        self._emit_state_changed()
        return code

    def revoke_all_sessions(self) -> int:
        with self._lock:
            n = len(self._sessions)
            self._sessions.clear()
        self._emit_state_changed()
        return n

    def start(self, *, port: int | None = None, local_only: bool | None = None) -> tuple[bool, str]:
        """启动本地只读 HTTP 服务；若指定端口被占用则返回清晰错误提示。"""
        with self._lock:
            if self._httpd is not None:
                return True, f"手机远程查看已在运行（端口 {self._bound_port}）。"
            if port is not None:
                self._requested_port = self._clamp_port(port)
            if local_only is not None:
                self._local_only = bool(local_only)
            bind_host = "127.0.0.1" if self._local_only else "0.0.0.0"
            bind_port = self._requested_port
            self._pair_code = generate_pair_code()
            self._sessions.clear()
            self._fail_tracker.clear()

        handler_cls = self._make_handler()
        try:
            httpd = _QuietThreadingHTTPServer((bind_host, bind_port), handler_cls)
            actual_port = int(httpd.server_address[1])
        except OSError as exc:
            return False, f"无法启动手机远程查看（端口 {bind_port} 可能被占用）：{exc}"

        th = threading.Thread(
            target=httpd.serve_forever,
            kwargs={"poll_interval": 0.25},
            name="svhp_remote_view",
            daemon=True,
        )
        with self._lock:
            self._httpd = httpd
            self._bound_port = actual_port
            self._thread = th
        th.start()
        log.info("手机远程查看服务已开启（只读模式，监听 %s:%d）。", bind_host, actual_port)
        self._emit_state_changed()
        return True, f"手机远程查看已开启（端口 {actual_port}）。"

    def stop(self) -> None:
        """优雅关闭 HTTP 服务并清空全部已配对会话。"""
        with self._lock:
            httpd = self._httpd
            th = self._thread
            self._httpd = None
            self._thread = None
            self._bound_port = 0
            self._sessions.clear()
            self._frame_cache_bytes = None
            self._frame_cache_ts = 0.0
        if httpd is not None:
            try:
                httpd.shutdown()
            except Exception:  # noqa: BLE001
                pass
            try:
                httpd.server_close()
            except Exception:  # noqa: BLE001
                pass
            if th is not None and th.is_alive():
                th.join(timeout=1.5)
            log.info("手机远程查看服务已关闭。")
            self._emit_state_changed()

    def _emit_state_changed(self) -> None:
        cb = self._on_state_changed
        if callable(cb):
            try:
                cb()
            except Exception:  # noqa: BLE001
                pass

    # ---------- 鉴权与缓存内部方法 ----------
    def _verify_session(self, sid: str) -> bool:
        if not sid:
            return False
        with self._lock:
            info = self._sessions.get(sid)
            if info is None:
                return False
            info["last_seen"] = time.monotonic()
            return True

    def _try_pair(self, client_ip: str, code: str, user_agent: str) -> tuple[bool, str, str]:
        now = time.monotonic()
        clean_code = str(code or "").strip()
        with self._lock:
            fails, lock_until = self._fail_tracker.get(client_ip, (0, 0.0))
            if lock_until > now:
                wait_s = int(max(1, round(lock_until - now)))
                return False, "", f"输错次数过多，请 {wait_s} 秒后再试。"
            if not clean_code or not hmac.compare_digest(clean_code, self._pair_code):
                fails += 1
                if fails >= MAX_PAIR_FAILS:
                    self._fail_tracker[client_ip] = (0, now + PAIR_LOCKOUT_S)
                    return False, "", "配对码连续输错 5 次，已暂停验证 60 秒。"
                self._fail_tracker[client_ip] = (fails, 0.0)
                return False, "", f"配对码不正确（还可再试 {MAX_PAIR_FAILS - fails} 次）。"
            # 配对成功
            self._fail_tracker.pop(client_ip, None)
            sid = secrets.token_urlsafe(24)
            self._sessions[sid] = {
                "device": _classify_device_ua(user_agent),
                "last_seen": now,
            }
        self._emit_state_changed()
        return True, sid, "配对成功"

    def _logout_session(self, sid: str) -> None:
        if not sid:
            return
        removed = False
        with self._lock:
            if sid in self._sessions:
                self._sessions.pop(sid, None)
                removed = True
        if removed:
            self._emit_state_changed()

    def _get_snapshot_json(self) -> dict[str, Any]:
        try:
            snap = self._snapshot_provider()
        except Exception as exc:  # noqa: BLE001
            snap = RemoteViewSnapshot(status_text=f"读取状态异常：{exc}")
        payload = snap.to_api_dict(frame_available=self._frame_provider is not None)
        low_bw = self.low_bandwidth
        payload["low_bandwidth"] = low_bw
        payload["frame_refresh_ms"] = 5000 if low_bw else 3200
        return payload

    def _get_frame_jpeg(self, *, force: bool = False) -> tuple[bytes | None, str, str]:
        """返回 (jpeg_bytes, clock_str, reason_if_none)，带节流缓存与单飞锁防并发重复抓帧编码。"""
        if self._frame_provider is None:
            return None, "", "未启用画面采集"
        now = time.monotonic()
        with self._lock:
            if (
                not force
                and self._frame_cache_bytes is not None
                and (now - self._frame_cache_ts) < self._frame_cache_ttl_s
            ):
                return self._frame_cache_bytes, self._frame_cache_clock, ""

        with self._frame_fetch_lock:
            now = time.monotonic()
            with self._lock:
                if (
                    not force
                    and self._frame_cache_bytes is not None
                    and (now - self._frame_cache_ts) < self._frame_cache_ttl_s
                ):
                    return self._frame_cache_bytes, self._frame_cache_clock, ""

            try:
                raw_img, reason = self._frame_provider()
            except Exception as exc:  # noqa: BLE001
                return None, "", f"暂时无法获取画面：{exc}"

            if raw_img is None:
                return None, "", reason or "游戏未运行或当前窗口已最小化"

            if self.low_bandwidth:
                jpeg = prepare_remote_jpeg(raw_img, max_width=LOW_BW_MAX_WIDTH, quality=LOW_BW_JPEG_QUALITY)
            else:
                jpeg = prepare_remote_jpeg(raw_img)
            if jpeg is None:
                return None, "", "画面编码失败"
            clock_str = datetime.now().strftime("%H:%M:%S")
            with self._lock:
                self._frame_cache_bytes = jpeg
                self._frame_cache_ts = time.monotonic()
                self._frame_cache_clock = clock_str
                self._frame_cache_reason = ""
            return jpeg, clock_str, ""

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        srv = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                # 静默标准库 stderr 访问日志，避免刷屏与泄露路径
                return

            def _client_ip(self) -> str:
                return str(self.client_address[0] if self.client_address else "")

            def _cookie_sid(self) -> str:
                raw_cookie = self.headers.get("Cookie", "")
                if not raw_cookie:
                    return ""
                jar = http.cookies.SimpleCookie()
                try:
                    jar.load(raw_cookie)
                except http.cookies.CookieError:
                    return ""
                morsel = jar.get(COOKIE_NAME)
                return str(morsel.value) if morsel is not None else ""

            def _check_ip(self) -> bool:
                if is_allowed_client_ip(self._client_ip()):
                    return True
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "仅允许局域网或本机访问"})
                return False

            def _send_common_headers(self, content_type: str, length: int, extra: dict[str, str] | None = None) -> None:
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(length))
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                if extra:
                    for k, v in extra.items():
                        self.send_header(k, v)
                self.end_headers()

            def _send_json(self, status: int, data: dict[str, Any], extra: dict[str, str] | None = None) -> None:
                body = json.dumps(data, ensure_ascii=False).encode("utf-8")
                self.send_response(int(status))
                self._send_common_headers("application/json; charset=utf-8", len(body), extra)
                self.wfile.write(body)

            def _send_html_bytes(self, status: int, body: bytes) -> None:
                self.send_response(int(status))
                self._send_common_headers("text/html; charset=utf-8", len(body))
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                if not self._check_ip():
                    return
                parsed = urllib.parse.urlsplit(self.path)
                path = parsed.path

                if path in ("/", "/index.html"):
                    paired = srv._verify_session(self._cookie_sid())
                    self._send_html_bytes(HTTPStatus.OK, _render_mobile_html_bytes(paired=paired))
                    return

                if path == "/api/status":
                    if not srv._verify_session(self._cookie_sid()):
                        self._send_json(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "请先输入 6 位配对码"})
                        return
                    payload = srv._get_snapshot_json()
                    payload["ok"] = True
                    self._send_json(HTTPStatus.OK, payload)
                    return

                if path == "/api/frame":
                    if not srv._verify_session(self._cookie_sid()):
                        self._send_json(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "请先输入 6 位配对码"})
                        return
                    qs = urllib.parse.parse_qs(parsed.query)
                    force = qs.get("force", ["0"])[0] == "1"
                    jpeg, clock_str, reason = srv._get_frame_jpeg(force=force)
                    if jpeg is None:
                        self.send_response(int(HTTPStatus.NO_CONTENT))
                        self._send_common_headers(
                            "text/plain; charset=utf-8",
                            0,
                            {"X-Frame-Reason": urllib.parse.quote(reason or "暂无画面")},
                        )
                        return
                    self.send_response(int(HTTPStatus.OK))
                    self._send_common_headers(
                        "image/jpeg",
                        len(jpeg),
                        {"X-Frame-Time": clock_str},
                    )
                    self.wfile.write(jpeg)
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "接口不存在"})

            def do_POST(self) -> None:  # noqa: N802
                if not self._check_ip():
                    return
                path = urllib.parse.urlsplit(self.path).path

                if path == "/api/pair":
                    try:
                        length = int(self.headers.get("Content-Length", "0"))
                    except ValueError:
                        length = 0
                    if length <= 0 or length > 4096:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "请求格式无效"})
                        return
                    raw = self.rfile.read(length).decode("utf-8", errors="replace")
                    try:
                        data = json.loads(raw)
                        code = str(data.get("code") or "") if isinstance(data, dict) else ""
                    except Exception:
                        code = ""
                    ok, sid, msg = srv._try_pair(self._client_ip(), code, self.headers.get("User-Agent", ""))
                    if not ok:
                        self._send_json(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": msg})
                        return
                    cookie_val = f"{COOKIE_NAME}={sid}; Path=/; HttpOnly; SameSite=Strict"
                    self._send_json(HTTPStatus.OK, {"ok": True, "message": msg}, {"Set-Cookie": cookie_val})
                    return

                if path == "/api/logout":
                    srv._logout_session(self._cookie_sid())
                    expired = f"{COOKIE_NAME}=; Path=/; Max-Age=0; HttpOnly; SameSite=Strict"
                    self._send_json(HTTPStatus.OK, {"ok": True}, {"Set-Cookie": expired})
                    return

                self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"ok": False, "error": "此看板仅支持只读查看"})

        return _Handler


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


@functools.lru_cache(maxsize=2)
def _render_mobile_html_bytes(*, paired: bool) -> bytes:
    """缓存预编码的 UTF-8 HTML 字节，避免每次 GET / 重复拼接与编码。"""
    return _render_mobile_html(paired=paired).encode("utf-8")


def _render_mobile_html(*, paired: bool) -> str:
    """渲染零外部 CDN 依赖的午夜雾蓝 × 鎏金风格手机只读看板。"""
    initial_paired = "true" if paired else "false"
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1">
<title>SilverRoutine · 手机远程查看</title>
<style>
  :root {{
    --bg: #080C18; --card: #121A30; --border: #3B496B;
    --gold: #C9A961; --gold-hi: #F2DFA8; --ivory: #F2EDE0;
    --mist: #9BA8C4; --jade: #5EC29A; --amber: #E4A84E; --crimson: #E06050;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 14px; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif;
    background: radial-gradient(circle at top, #141F3E 0%, var(--bg) 68%);
    color: var(--ivory); min-height: 100vh;
  }}
  .wrap {{ max-width: 720px; margin: 0 auto; }}
  .header {{ display: flex; align-items: center; justify-content: space-between; margin-bottom: 12px; }}
  .brand {{ font-size: 18px; font-weight: 700; color: var(--gold-hi); letter-spacing: 0.5px; }}
  .badge {{ font-size: 12px; padding: 3px 10px; border-radius: 999px; border: 1px solid var(--border); color: var(--mist); }}
  .badge.run {{ border-color: var(--jade); color: var(--jade); }}
  .badge.err {{ border-color: var(--crimson); color: var(--crimson); }}
  .card {{
    background: rgba(18, 26, 48, 0.9); border: 1px solid rgba(110, 126, 161, 0.45);
    border-radius: 12px; padding: 14px 16px; margin-bottom: 12px;
  }}
  .card-title {{ font-size: 14px; font-weight: 700; color: var(--gold-hi); margin: 0 0 10px; display: flex; justify-content: space-between; align-items: center; }}
  .muted {{ color: var(--mist); font-size: 12.5px; line-height: 1.55; }}
  .pair-box {{ max-width: 380px; margin: 48px auto; text-align: center; }}
  .pair-input {{
    width: 100%; font-size: 26px; letter-spacing: 10px; text-align: center; padding: 12px;
    border-radius: 10px; border: 1px solid var(--gold); background: #0B1224; color: var(--gold-hi);
    outline: none; margin: 14px 0 10px;
  }}
  .btn {{
    display: inline-block; padding: 9px 16px; border-radius: 8px; border: 1px solid var(--gold);
    background: linear-gradient(180deg, rgba(201,169,97,0.28), rgba(122,103,64,0.32));
    color: var(--gold-hi); font-size: 13.5px; font-weight: 600; cursor: pointer;
  }}
  .btn.full {{ width: 100%; padding: 11px; }}
  .btn.ghost {{ border-color: var(--border); background: transparent; color: var(--mist); font-weight: 500; padding: 6px 12px; font-size: 12px; }}
  .err-msg {{ color: var(--crimson); font-size: 12.5px; min-height: 18px; margin-top: 6px; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
  .stat {{ background: rgba(8,12,24,0.55); border-radius: 8px; padding: 9px 11px; }}
  .stat .k {{ font-size: 11.5px; color: var(--mist); }}
  .stat .v {{ font-size: 14px; font-weight: 600; margin-top: 3px; color: var(--ivory); }}
  .step {{ display: flex; justify-content: space-between; gap: 8px; padding: 7px 0; border-bottom: 1px dashed rgba(110,126,161,0.25); font-size: 13px; }}
  .step:last-child {{ border-bottom: none; }}
  .st-running {{ color: var(--gold-hi); }} .st-done {{ color: var(--jade); }} .st-failed {{ color: var(--crimson); }} .st-idle {{ color: var(--mist); }}
  .frame-wrap {{ position: relative; background: #060912; border-radius: 8px; overflow: hidden; min-height: 160px; display: flex; align-items: center; justify-content: center; }}
  .frame-wrap img {{ width: 100%; display: block; }}
  .frame-ts {{ position: absolute; right: 8px; bottom: 6px; font-size: 11px; background: rgba(0,0,0,0.65); color: var(--ivory); padding: 2px 7px; border-radius: 4px; }}
  .logs {{ font-family: ui-monospace, Consolas, monospace; font-size: 12px; line-height: 1.5; max-height: 220px; overflow-y: auto; color: #D4DCEC; white-space: pre-wrap; word-break: break-word; }}
  .hide {{ display: none !important; }}
  .row-actions {{ display: flex; gap: 8px; align-items: center; }}
</style>
</head>
<body>
<div class="wrap">
  <div id="pairView" class="card pair-box {'hide' if paired else ''}">
    <div class="brand" style="font-size:20px;margin-bottom:6px;">SilverRoutine</div>
    <div class="muted">手机远程查看（纯只读 · 不可操控游戏）<br>请输入电脑端显示的 6 位配对码</div>
    <input id="codeInput" class="pair-input" type="tel" inputmode="numeric" maxlength="6" placeholder="000000" autocomplete="one-time-code">
    <button class="btn full" onclick="submitPair()">连接查看</button>
    <div id="pairErr" class="err-msg"></div>
  </div>

  <div id="dashView" class="{'' if paired else 'hide'}">
    <div class="header">
      <div>
        <div class="brand">SilverRoutine · 远程看板</div>
        <div class="muted" id="subTime">只读查看 · 正在同步状态…</div>
      </div>
      <span id="statusBadge" class="badge">就绪</span>
    </div>

    <div class="card">
      <div class="grid2">
        <div class="stat"><div class="k">当前目标</div><div class="v" id="taskLabel">-</div></div>
        <div class="stat"><div class="k">已运行时间</div><div class="v" id="elapsedText">0 秒</div></div>
        <div class="stat"><div class="k">预估精力</div><div class="v" id="staminaNow">-</div></div>
        <div class="stat"><div class="k">回满倒计时</div><div class="v" id="staminaFull">-</div></div>
      </div>
      <div id="lastResultBox" class="muted" style="margin-top:10px;"></div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>实时画面（左下角 UID 已遮挡）</span>
        <div class="row-actions">
          <button class="btn ghost" id="btnToggleFrame" onclick="toggleFrameAuto()">暂停自动刷新</button>
          <button class="btn ghost" onclick="refreshFrame(true)">刷新画面</button>
        </div>
      </div>
      <div class="frame-wrap">
        <img id="gameImg" class="hide" alt="游戏实时画面">
        <div id="frameEmpty" class="muted" style="padding:24px;text-align:center;">正在获取游戏画面…</div>
        <div id="frameTs" class="frame-ts hide"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-title"><span>当前步骤进度</span></div>
      <div id="stepsList" class="muted">暂无步骤信息</div>
    </div>

    <div class="card">
      <div class="card-title"><span>最近动态</span></div>
      <div id="logsBox" class="logs">暂无日志</div>
    </div>

    <div style="text-align:center; padding: 6px 0 18px;">
      <button class="btn ghost" onclick="logout()">退出此设备</button>
    </div>
  </div>
</div>
<script>
let isPaired = {initial_paired};
let frameAuto = true;
let frameRefreshMs = 3200;
let statusTimer = null;
let frameTimer = null;
let statusBusy = false;
let frameBusy = false;
let lastBlobUrl = null;

const STATE_MAP = {{
  running: ['进行中', 'st-running'],
  done: ['已完成', 'st-done'],
  failed: ['异常中断', 'st-failed'],
  planned: ['待执行', 'st-idle'],
  idle: ['等待中', 'st-idle']
}};

function fmtDur(sec) {{
  sec = Math.max(0, Math.floor(sec || 0));
  const m = Math.floor(sec / 60), s = sec % 60;
  return m > 0 ? `${{m}} 分 ${{s}} 秒` : `${{s}} 秒`;
}}

function showPair(msg) {{
  isPaired = false;
  clearInterval(statusTimer); clearInterval(frameTimer);
  document.getElementById('dashView').classList.add('hide');
  document.getElementById('pairView').classList.remove('hide');
  document.getElementById('pairErr').textContent = msg || '';
}}

async function submitPair() {{
  const code = (document.getElementById('codeInput').value || '').trim();
  const errEl = document.getElementById('pairErr');
  errEl.textContent = '';
  if (code.length !== 6) {{ errEl.textContent = '请输入 6 位数字配对码'; return; }}
  try {{
    const res = await fetch('/api/pair', {{
      method: 'POST', headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{code}})
    }});
    const data = await res.json();
    if (!res.ok || !data.ok) {{ errEl.textContent = data.error || '配对失败'; return; }}
    isPaired = true;
    document.getElementById('pairView').classList.add('hide');
    document.getElementById('dashView').classList.remove('hide');
    startPolling();
  }} catch (e) {{
    errEl.textContent = '连接电脑失败，请确认与电脑在同一网络';
  }}
}}

async function refreshStatus() {{
  if (!isPaired || statusBusy || document.hidden) return;
  statusBusy = true;
  try {{
    const res = await fetch('/api/status', {{cache: 'no-store'}});
    if (res.status === 401) {{ showPair('连接已断开，请重新输入配对码'); return; }}
    if (!res.ok) return;
    const d = await res.json();
    document.getElementById('subTime').textContent = `只读查看 · 同步时间 ${{d.server_time}} · v${{d.app_version}}`;
    const badge = document.getElementById('statusBadge');
    badge.textContent = d.status_text || (d.running ? '运行中' : '就绪');
    badge.className = 'badge ' + (d.running ? 'run' : (d.last_error_code ? 'err' : ''));
    document.getElementById('taskLabel').textContent = d.task_label || '今日行程';
    document.getElementById('elapsedText').textContent = fmtDur(d.elapsed_s);
    document.getElementById('staminaNow').textContent = d.stamina_now || '-';
    document.getElementById('staminaFull').textContent = d.stamina_full || '-';
    const lr = document.getElementById('lastResultBox');
    lr.textContent = d.last_result ? ('最近结果：' + d.last_result) : '';

    const sl = document.getElementById('stepsList');
    if (d.steps && d.steps.length) {{
      sl.innerHTML = d.steps.map(st => {{
        const pair = STATE_MAP[st.state] || ['等待中', 'st-idle'];
        return `<div class="step"><span>${{esc(st.name)}}</span><span class="${{pair[1]}}">${{pair[0]}}</span></div>`;
      }}).join('');
    }} else {{
      sl.textContent = '暂无步骤信息';
    }}
    const lb = document.getElementById('logsBox');
    lb.textContent = (d.logs && d.logs.length) ? d.logs.join('\\n') : '暂无动态';
    lb.scrollTop = lb.scrollHeight;
    if (d.frame_refresh_ms && d.frame_refresh_ms !== frameRefreshMs) {{
      frameRefreshMs = d.frame_refresh_ms;
      clearInterval(frameTimer);
      frameTimer = setInterval(() => {{ if (frameAuto) refreshFrame(false); }}, frameRefreshMs);
    }}
  }} catch (e) {{
    document.getElementById('subTime').textContent = '暂时连不上电脑，等待重连…';
  }} finally {{
    statusBusy = false;
  }}
}}

async function refreshFrame(force) {{
  if (!isPaired || frameBusy || (!force && document.hidden)) return;
  frameBusy = true;
  try {{
    const url = '/api/frame?t=' + Date.now() + (force ? '&force=1' : '');
    const res = await fetch(url, {{cache: 'no-store'}});
    if (res.status === 401) {{ showPair('连接已断开，请重新输入配对码'); return; }}
    const img = document.getElementById('gameImg');
    const empty = document.getElementById('frameEmpty');
    const tsEl = document.getElementById('frameTs');
    if (res.status === 204) {{
      const reason = decodeURIComponent(res.headers.get('X-Frame-Reason') || '游戏未启动或当前窗口已最小化');
      img.classList.add('hide'); tsEl.classList.add('hide');
      empty.textContent = reason; empty.classList.remove('hide');
      return;
    }}
    if (!res.ok) return;
    const blob = await res.blob();
    if (lastBlobUrl) URL.revokeObjectURL(lastBlobUrl);
    lastBlobUrl = URL.createObjectURL(blob);
    img.src = lastBlobUrl;
    img.classList.remove('hide'); empty.classList.add('hide');
    const fts = res.headers.get('X-Frame-Time') || '';
    if (fts) {{ tsEl.textContent = '截图时刻 ' + fts; tsEl.classList.remove('hide'); }}
  }} catch (e) {{}} finally {{
    frameBusy = false;
  }}
}}

function toggleFrameAuto() {{
  frameAuto = !frameAuto;
  document.getElementById('btnToggleFrame').textContent = frameAuto ? '暂停自动刷新' : '恢复自动刷新';
}}

async function logout() {{
  try {{ await fetch('/api/logout', {{method: 'POST'}}); }} catch (e) {{}}
  showPair('已退出当前设备');
}}

function esc(s) {{
  return String(s || '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
}}

function startPolling() {{
  refreshStatus(); refreshFrame(true);
  clearInterval(statusTimer); clearInterval(frameTimer);
  statusTimer = setInterval(refreshStatus, 2500);
  frameTimer = setInterval(() => {{ if (frameAuto) refreshFrame(false); }}, frameRefreshMs);
}}

document.addEventListener('visibilitychange', () => {{
  if (!document.hidden && isPaired) {{
    refreshStatus();
    if (frameAuto) refreshFrame(false);
  }}
}});
document.getElementById('codeInput').addEventListener('keydown', e => {{
  if (e.key === 'Enter') submitPair();
}});
if (isPaired) startPolling();
</script>
</body>
</html>
"""


__all__ = [
    "AccessEndpoint",
    "COOKIE_NAME",
    "DEFAULT_REMOTE_VIEW_PORT",
    "FRAME_CACHE_TTL_S",
    "RemoteViewServer",
    "RemoteViewSnapshot",
    "discover_access_urls",
    "encode_qr_matrix",
    "generate_pair_code",
    "is_allowed_client_ip",
    "prepare_remote_jpeg",
    "render_qr_image",
]
