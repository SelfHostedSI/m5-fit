"""Zero-dependency Python 3.13 stdlib RFC 8032 Ed25519 implementation."""
from __future__ import annotations

import hashlib

# Curve25519 / Ed25519 constants (RFC 8032 Section 5.1)
P = 2**255 - 19
L = 2**252 + 27742317777372353535851937790883648493
D = (-121665 * pow(121666, P - 2, P)) % P
I_CONST = pow(2, (P - 1) // 4, P)

BX = 15112221349535400772501151409588531511454012693041857206046113283949847762202
BY = 46316835694926478169428394003475163141307993866256225615783033603165251855960
BASE = (BX % P, BY % P, 1, (BX * BY) % P)
IDENTITY = (0, 1, 1, 0)


def _edwards_add(pt1: tuple[int, int, int, int], pt2: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x1, y1, z1, t1 = pt1
    x2, y2, z2, t2 = pt2
    a = ((y1 - x1) * (y2 - x2)) % P
    b = ((y1 + x1) * (y2 + x2)) % P
    c = (2 * D * t1 * t2) % P
    d = (2 * z1 * z2) % P
    e = (b - a) % P
    f = (d - c) % P
    g = (d + c) % P
    h = (b + a) % P
    return (e * f) % P, (g * h) % P, (f * g) % P, (e * h) % P


def _edwards_double(pt: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x1, y1, z1, _ = pt
    a = (x1 * x1) % P
    b = (y1 * y1) % P
    c = (2 * z1 * z1) % P
    d = (-a) % P
    e = ((x1 + y1) * (x1 + y1) - a - b) % P
    g = (d + b) % P
    f = (g - c) % P
    h = (d - b) % P
    return (e * f) % P, (g * h) % P, (f * g) % P, (e * h) % P


def _scalarmult(pt: tuple[int, int, int, int], e: int) -> tuple[int, int, int, int]:
    res = IDENTITY
    acc = pt
    while e > 0:
        if e & 1:
            res = _edwards_add(res, acc)
        acc = _edwards_double(acc)
        e >>= 1
    return res


def _encode_point(pt: tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = pt
    zi = pow(z, P - 2, P)
    xp = (x * zi) % P
    yp = (y * zi) % P
    arr = bytearray(yp.to_bytes(32, "little"))
    arr[31] |= (xp & 1) << 7
    return bytes(arr)


def _decode_point(enc: bytes) -> tuple[int, int, int, int] | None:
    if len(enc) != 32:
        return None
    y = int.from_bytes(enc, "little") & ((1 << 255) - 1)
    if y >= P:
        return None
    x_lsb = enc[31] >> 7
    y2 = (y * y) % P
    u = (y2 - 1) % P
    v = (D * y2 + 1) % P
    uv3 = (u * pow(v, 3, P)) % P
    uv7 = (u * pow(v, 7, P)) % P
    x = (uv3 * pow(uv7, (P - 5) // 8, P)) % P
    vx2 = (v * x * x) % P
    if vx2 == u:
        pass
    elif vx2 == (-u) % P:
        x = (x * I_CONST) % P
    else:
        return None
    if x == 0 and x_lsb == 1:
        return None
    if (x & 1) != x_lsb:
        x = P - x
    return x, y, 1, (x * y) % P


def _clamp(h32: bytes) -> int:
    a = bytearray(h32)
    a[0] &= 248
    a[31] &= 127
    a[31] |= 64
    return int.from_bytes(a, "little")


def public_key(priv32: bytes) -> bytes:
    """Derive 32-byte Ed25519 public key from 32-byte seed."""
    if len(priv32) != 32:
        raise ValueError("Ed25519 seed must be 32 bytes")
    h = hashlib.sha512(priv32).digest()
    s = _clamp(h[:32])
    return _encode_point(_scalarmult(BASE, s))


def sign(priv32: bytes, msg: bytes) -> bytes:
    """Sign msg with 32-byte Ed25519 seed per RFC 8032."""
    if len(priv32) != 32:
        raise ValueError("Ed25519 seed must be 32 bytes")
    h = hashlib.sha512(priv32).digest()
    s = _clamp(h[:32])
    prefix = h[32:]
    pub = _encode_point(_scalarmult(BASE, s))
    r = int.from_bytes(hashlib.sha512(prefix + msg).digest(), "little") % L
    r_enc = _encode_point(_scalarmult(BASE, r))
    k = int.from_bytes(hashlib.sha512(r_enc + pub + msg).digest(), "little") % L
    sig_s = (r + k * s) % L
    return r_enc + sig_s.to_bytes(32, "little")


def verify(pub32: bytes, msg: bytes, sig64: bytes) -> bool:
    """Verify 64-byte Ed25519 signature strictly (canonical R, S < L, cofactor check)."""
    if len(pub32) != 32 or len(sig64) != 64:
        return False
    a_pt = _decode_point(pub32)
    r_pt = _decode_point(sig64[:32])
    if a_pt is None or r_pt is None:
        return False
    # Reject small-order public keys (8 * A == IDENTITY)
    if _encode_point(_scalarmult(a_pt, 8)) == _encode_point(IDENTITY):
        return False
    s_int = int.from_bytes(sig64[32:], "little")
    if s_int >= L:
        return False
    k = int.from_bytes(hashlib.sha512(sig64[:32] + pub32 + msg).digest(), "little") % L
    lhs = _scalarmult(BASE, s_int)
    rhs = _edwards_add(r_pt, _scalarmult(a_pt, k))
    # Cofactor-cleared check 8*lhs == 8*rhs
    lhs8 = _scalarmult(lhs, 8)
    rhs8 = _scalarmult(rhs, 8)
    return _encode_point(lhs8) == _encode_point(rhs8)
