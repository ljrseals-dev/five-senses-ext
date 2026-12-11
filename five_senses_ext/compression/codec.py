"""Lossless byte codec: 32-bit binary arithmetic coder + integer context-mixing model.

Closes the gap named in the architecture package (issue #28 scope): a real
arithmetic coder and a small neural (logistic-mixing) byte model.

Determinism: every probability, weight and table is an integer; there is no
floating point anywhere on the encode/decode path, so output is bit-identical
across platforms and Python versions.

Honesty: if modelling does not shrink the input, the container stores it raw
(mode 0). `ratio()` reports the real stored size, never a theoretical one.

Container: MAGIC(4) | mode(1) | length(u32 BE) | crc32(u32 BE) | payload
"""
from __future__ import annotations

import struct
import zlib

MAGIC = b"5SBC"
MODE_RAW = 0
MODE_CM = 1
_HEADER = struct.Struct(">4sBII")


class CodecError(ValueError):
    pass


# ---- integer squash/stretch (lpaq-style interpolation tables) ---------------
_SQ = (1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546,
       2047, 2549, 2994, 3348, 3607, 3785, 3901, 3975, 4022, 4050, 4068, 4079,
       4085, 4089, 4092, 4093, 4094)


def _squash(d: int) -> int:
    if d > 2047:
        return 4095
    if d < -2047:
        return 0
    w = d & 127
    i = (d >> 7) + 16
    return (_SQ[i] * (128 - w) + _SQ[i + 1] * w + 64) >> 7


def _build_stretch():
    t = [0] * 4096
    pi = 0
    for x in range(-2047, 2048):
        v = _squash(x)
        for i in range(pi, v + 1):
            t[i] = x
        pi = v + 1
    for i in range(pi, 4096):
        t[i] = 2047
    return t


_STRETCH = _build_stretch()

_MASK32 = 0xFFFFFFFF
_NCTX = 5            # orders 0,1,2,3,4 (hashed)
_TBITS = 18          # 2^18 slots per context table
_TMASK = (1 << _TBITS) - 1
_RATE = 4


class _Model:
    """Predicts P(bit=1) as a 12-bit integer; learns from each coded bit."""

    def __init__(self):
        self.tables = [[32768] * (1 << _TBITS) for _ in range(_NCTX)]
        # one weight vector per partial-byte state c0 (256), +1 bias input
        self.weights = [[(1 << 16) // 3] * (_NCTX + 1) for _ in range(256)]
        self.hist = 0            # last 4 bytes
        self.c0 = 1              # partial byte with leading 1
        self.base = [0] * _NCTX
        self._rebase()
        self.idx = [0] * _NCTX
        self.st = [0] * (_NCTX + 1)
        self.pr = 2048

    def _rebase(self):
        h = self.hist
        for k in range(_NCTX):
            ctx = h & ((1 << (8 * k)) - 1) if k else 0
            self.base[k] = ((ctx + 1) * (0x9E3779B1 + 2 * k + 1)) & _MASK32

    def predict(self) -> int:
        c0 = self.c0
        st = self.st
        w = self.weights[c0]
        dot = 0
        for k in range(_NCTX):
            i = (((self.base[k] ^ (c0 * 0x45D9F3B)) * 0x2545F491) >> 8) & _TMASK
            self.idx[k] = i
            s = _STRETCH[self.tables[k][i] >> 4]
            st[k] = s
            dot += w[k] * s
        st[_NCTX] = 256
        dot += w[_NCTX] * 256
        p = _squash(dot >> 16)
        self.pr = min(4094, max(1, p))
        return self.pr

    def update(self, y: int):
        err = ((y << 12) - self.pr) * 6
        w = self.weights[self.c0]
        st = self.st
        for k in range(_NCTX + 1):
            w[k] += (st[k] * err + 0x2000) >> 14
        target = 65535 if y else 0
        for k in range(_NCTX):
            t = self.tables[k]
            i = self.idx[k]
            t[i] += (target - t[i]) >> _RATE
        self.c0 = (self.c0 << 1) | y
        if self.c0 >= 256:
            self.hist = ((self.hist << 8) | (self.c0 & 255)) & _MASK32
            self.c0 = 1
            self._rebase()


class _Encoder:
    def __init__(self):
        self.x1, self.x2 = 0, _MASK32
        self.out = bytearray()

    def encode(self, y: int, p: int):
        xmid = self.x1 + ((self.x2 - self.x1) >> 12) * p
        if y:
            self.x2 = xmid
        else:
            self.x1 = xmid + 1
        while ((self.x1 ^ self.x2) & 0xFF000000) == 0:
            self.out.append(self.x2 >> 24)
            self.x1 = (self.x1 << 8) & _MASK32
            self.x2 = ((self.x2 << 8) & _MASK32) | 255

    def flush(self) -> bytes:
        v = self.x1
        for _ in range(4):
            self.out.append(v >> 24)
            v = (v << 8) & _MASK32
        return bytes(self.out)


class _Decoder:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0
        self.x1, self.x2 = 0, _MASK32
        self.x = 0
        for _ in range(4):
            self.x = (self.x << 8) | self._next()

    def _next(self) -> int:
        if self.pos < len(self.data):
            b = self.data[self.pos]
            self.pos += 1
            return b
        self.pos += 1
        return 0

    def decode(self, p: int) -> int:
        xmid = self.x1 + ((self.x2 - self.x1) >> 12) * p
        if self.x <= xmid:
            y = 1
            self.x2 = xmid
        else:
            y = 0
            self.x1 = xmid + 1
        while ((self.x1 ^ self.x2) & 0xFF000000) == 0:
            self.x1 = (self.x1 << 8) & _MASK32
            self.x2 = ((self.x2 << 8) & _MASK32) | 255
            self.x = ((self.x << 8) & _MASK32) | self._next()
        return y


def _cm_encode(data: bytes) -> bytes:
    m, enc = _Model(), _Encoder()
    for byte in data:
        for bit in range(7, -1, -1):
            y = (byte >> bit) & 1
            enc.encode(y, m.predict())
            m.update(y)
    return enc.flush()


def _cm_decode(payload: bytes, n: int) -> bytes:
    m, dec = _Model(), _Decoder(payload)
    out = bytearray()
    for _ in range(n):
        c = 0
        for _ in range(8):
            y = dec.decode(m.predict())
            m.update(y)
            c = (c << 1) | y
        out.append(c)
    return bytes(out)


def compress(data: bytes) -> bytes:
    data = bytes(data)
    if len(data) > _MASK32:
        raise CodecError("input too large for u32 length field")
    crc = zlib.crc32(data) & _MASK32
    if data:
        payload = _cm_encode(data)
        if len(payload) < len(data):
            return _HEADER.pack(MAGIC, MODE_CM, len(data), crc) + payload
    return _HEADER.pack(MAGIC, MODE_RAW, len(data), crc) + data


def decompress(blob: bytes) -> bytes:
    blob = bytes(blob)
    if len(blob) < _HEADER.size:
        raise CodecError("truncated header")
    magic, mode, n, crc = _HEADER.unpack_from(blob)
    if magic != MAGIC:
        raise CodecError("bad magic")
    payload = blob[_HEADER.size:]
    if mode == MODE_RAW:
        if len(payload) != n:
            raise CodecError("raw length mismatch")
        out = payload
    elif mode == MODE_CM:
        out = _cm_decode(payload, n)
    else:
        raise CodecError("unknown mode %d" % mode)
    if zlib.crc32(out) & _MASK32 != crc:
        raise CodecError("checksum mismatch (corrupt input)")
    return out


def ratio(original: bytes) -> float:
    """Real stored-size ratio (compressed/original, container overhead included)."""
    return len(compress(original)) / max(1, len(original))
