"""零依赖纯标准库 RFC 8032 Ed25519 签名验证与生成工具（用于更新清单防篡改验签）。"""

from __future__ import annotations

import hashlib
import secrets

_P = 2**255 - 19
_L = 2**252 + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, -1, _P)) % _P
_I = pow(2, (_P - 1) // 4, _P)

_BY = (4 * pow(5, -1, _P)) % _P


def _recover_x(y: int, sign: int) -> int | None:
    if y >= _P:
        return None
    x2 = ((y * y - 1) * pow((_D * y * y + 1) % _P, -1, _P)) % _P
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P != 0:
        x = (x * _I) % _P
    if (x * x - x2) % _P != 0:
        return None
    if (x & 1) != sign:
        x = _P - x
    return x


_BX = _recover_x(_BY, 0)
assert _BX is not None
_BASE = (_BX, _BY, 1, (_BX * _BY) % _P)
_NEUTRAL = (0, 1, 1, 0)


def _point_add(
    p1: tuple[int, int, int, int],
    p2: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % _P
    b = ((y1 + x1) * (y2 + x2)) % _P
    c = (2 * _D * t1 * t2) % _P
    d = (2 * z1 * z2) % _P
    e = (b - a) % _P
    f = (d - c) % _P
    g = (d + c) % _P
    h = (b + a) % _P
    return ((e * f) % _P, (g * h) % _P, (f * g) % _P, (e * h) % _P)


def _scalar_mul(k: int, point: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    res = _NEUTRAL
    cur = point
    n = int(k)
    while n > 0:
        if n & 1:
            res = _point_add(res, cur)
        cur = _point_add(cur, cur)
        n >>= 1
    return res


def _encode_point(point: tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = point
    zi = pow(z, -1, _P)
    x = (x * zi) % _P
    y = (y * zi) % _P
    out = bytearray(y.to_bytes(32, "little"))
    if x & 1:
        out[31] |= 0x80
    return bytes(out)


def _decode_point(raw: bytes) -> tuple[int, int, int, int] | None:
    if len(raw) != 32:
        return None
    y_bytes = bytearray(raw)
    sign = (y_bytes[31] >> 7) & 1
    y_bytes[31] &= 0x7F
    y = int.from_bytes(y_bytes, "little")
    x = _recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, (x * y) % _P)


def _points_equal(p1: tuple[int, int, int, int], p2: tuple[int, int, int, int]) -> bool:
    x1, y1, z1, _ = p1
    x2, y2, z2, _ = p2
    return ((x1 * z2 - x2 * z1) % _P == 0) and ((y1 * z2 - y2 * z1) % _P == 0)


def _expand_seed(seed: bytes) -> tuple[int, bytes]:
    if len(seed) != 32:
        raise ValueError("Ed25519 私钥种子必须为 32 字节")
    h = bytearray(hashlib.sha512(seed).digest())
    h[0] &= 248
    h[31] &= 127
    h[31] |= 64
    scalar = int.from_bytes(h[:32], "little")
    return scalar, bytes(h[32:])


def generate_keypair() -> tuple[bytes, bytes]:
    """生成一对 Ed25519 密钥，返回 `(seed_32b, public_key_32b)`。"""
    seed = secrets.token_bytes(32)
    return seed, public_key_from_seed(seed)


def public_key_from_seed(seed: bytes) -> bytes:
    """从 32 字节私钥种子派生 32 字节公钥。"""
    scalar, _ = _expand_seed(seed)
    return _encode_point(_scalar_mul(scalar, _BASE))


def sign_bytes(seed: bytes, message: bytes) -> bytes:
    """使用 32 字节私钥种子对消息生成 64 字节 RFC 8032 Ed25519 签名。"""
    scalar, prefix = _expand_seed(seed)
    pub = _encode_point(_scalar_mul(scalar, _BASE))
    r = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % _L
    r_bytes = _encode_point(_scalar_mul(r, _BASE))
    k = int.from_bytes(hashlib.sha512(r_bytes + pub + message).digest(), "little") % _L
    s = (r + k * scalar) % _L
    return r_bytes + s.to_bytes(32, "little")


def verify_bytes(public_key: bytes, message: bytes, signature: bytes) -> bool:
    """验证 64 字节 RFC 8032 Ed25519 签名（任何格式异常安全返回 False，绝不外抛）。"""
    try:
        if len(public_key) != 32 or len(signature) != 64:
            return False
        pub_pt = _decode_point(public_key)
        r_bytes = signature[:32]
        r_pt = _decode_point(r_bytes)
        s = int.from_bytes(signature[32:], "little")
        if pub_pt is None or r_pt is None or s >= _L:
            return False
        k = int.from_bytes(hashlib.sha512(r_bytes + public_key + message).digest(), "little") % _L
        lhs = _scalar_mul(s, _BASE)
        rhs = _point_add(r_pt, _scalar_mul(k, pub_pt))
        return _points_equal(lhs, rhs)
    except Exception:  # noqa: BLE001
        return False


def verify_hex_signature(public_key_hex: str, message: bytes, signature_hex: str) -> bool:
    """使用十六进制编码的公钥与签名执行验证。"""
    try:
        pub = bytes.fromhex(str(public_key_hex or "").strip())
        sig = bytes.fromhex(str(signature_hex or "").strip())
    except ValueError:
        return False
    return verify_bytes(pub, message, sig)
