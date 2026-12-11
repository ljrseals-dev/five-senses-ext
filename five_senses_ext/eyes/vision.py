"""Classical Eyes: dependency-free image features (no neural net, no network).

Accepts binary/ASCII Netpbm (PGM P2/P5, PPM P3/P6). Convert other formats
upstream (e.g. `convert in.png out.ppm`). Produces an Observation; it never
asserts what is *in* the image, only measured facts about pixels.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from ..core.provenance import Observation, sha256_hex

Gray = List[List[int]]


class ImageError(ValueError):
    pass


def _tokens(data: bytes, pos: int, count: int) -> Tuple[List[int], int]:
    out: List[int] = []
    n = len(data)
    while len(out) < count:
        while pos < n and data[pos] in b" \t\r\n":
            pos += 1
        if pos < n and data[pos] == 0x23:  # '#': comment to end of line
            while pos < n and data[pos] not in b"\r\n":
                pos += 1
            continue
        start = pos
        while pos < n and data[pos] not in b" \t\r\n":
            pos += 1
        if start == pos:
            raise ImageError("truncated Netpbm header")
        try:
            out.append(int(data[start:pos]))
        except ValueError as e:
            raise ImageError("bad Netpbm token") from e
    return out, pos


def decode_netpbm(data: bytes) -> Tuple[int, int, int, List[int]]:
    """Return (width, height, channels, flat samples scaled to 0..255)."""
    if len(data) < 3 or data[0:1] != b"P" or data[1:2] not in b"2356":
        raise ImageError("not a PGM/PPM (P2/P3/P5/P6) file")
    kind = int(data[1:2])
    channels = 1 if kind in (2, 5) else 3
    (w, h, maxv), pos = _tokens(data, 2, 3)
    if w <= 0 or h <= 0 or not (0 < maxv < 65536):
        raise ImageError("invalid dimensions or maxval")
    if w * h > 50_000_000:
        raise ImageError("image too large")
    need = w * h * channels
    if kind in (2, 3):
        vals, _ = _tokens(data, pos, need)
    else:
        pos += 1  # single whitespace after maxval
        width = 2 if maxv > 255 else 1
        raw = data[pos:pos + need * width]
        if len(raw) != need * width:
            raise ImageError("truncated pixel data")
        vals = list(raw) if width == 1 else [
            (raw[i] << 8) | raw[i + 1] for i in range(0, len(raw), 2)]
    if any(v < 0 or v > maxv for v in vals):
        raise ImageError("sample exceeds maxval")
    if maxv != 255:
        vals = [v * 255 // maxv for v in vals]
    return w, h, channels, vals


def to_gray(w: int, h: int, channels: int, vals: List[int]) -> Gray:
    rows: Gray = []
    for y in range(h):
        base = y * w * channels
        if channels == 1:
            rows.append(vals[base:base + w])
        else:  # integer Rec.601 luma
            rows.append([(299 * vals[base + 3 * x] + 587 * vals[base + 3 * x + 1]
                          + 114 * vals[base + 3 * x + 2]) // 1000 for x in range(w)])
    return rows


def resize_box(g: Gray, tw: int, th: int) -> Gray:
    h, w = len(g), len(g[0])
    out: Gray = []
    for ty in range(th):
        y0, y1 = ty * h // th, max(ty * h // th + 1, (ty + 1) * h // th)
        row = []
        for tx in range(tw):
            x0, x1 = tx * w // tw, max(tx * w // tw + 1, (tx + 1) * w // tw)
            s = n = 0
            for y in range(y0, min(y1, h)):
                seg = g[y][x0:min(x1, w)]
                s += sum(seg)
                n += len(seg)
            row.append(s // max(1, n))
        out.append(row)
    return out


def sobel_edge_density(g: Gray, threshold: int = 96) -> float:
    h, w = len(g), len(g[0])
    if h < 3 or w < 3:
        return 0.0
    hits = 0
    for y in range(1, h - 1):
        a, b, c = g[y - 1], g[y], g[y + 1]
        for x in range(1, w - 1):
            gx = (a[x + 1] + 2 * b[x + 1] + c[x + 1]) - (a[x - 1] + 2 * b[x - 1] + c[x - 1])
            gy = (c[x - 1] + 2 * c[x] + c[x + 1]) - (a[x - 1] + 2 * a[x] + a[x + 1])
            if abs(gx) + abs(gy) > threshold:
                hits += 1
    return hits / ((h - 2) * (w - 2))


def bit_signature(g: Gray, side: int = 16) -> List[int]:
    """Bipolar (+1/-1) pattern: side*side box-downsampled pixels vs their mean."""
    small = resize_box(g, side, side)
    flat = [v for row in small for v in row]
    mean = sum(flat) // len(flat)
    return [1 if v >= mean else -1 for v in flat]


def observe_image(data: bytes, source: str, side: int = 16) -> Tuple[Observation, List[int]]:
    w, h, ch, vals = decode_netpbm(data)
    g = to_gray(w, h, ch, vals)
    flat = [v for row in g for v in row]
    total = sum(flat)
    cx = cy = 0.0
    if total:
        cx = sum(x * v for row in g for x, v in enumerate(row)) / total / max(1, w - 1)
        cy = sum(y * v for y, row in enumerate(g) for v in row) / total / max(1, h - 1)
    sig = bit_signature(g, side)
    feats: Dict[str, object] = {
        "width": w, "height": h, "channels": ch,
        "mean_luma": total / len(flat),
        "min_luma": min(flat), "max_luma": max(flat),
        "edge_density": round(sobel_edge_density(g), 6),
        "brightness_centroid": [round(cx, 4), round(cy, 4)],
        "signature_side": side,
        "signature_hex": "".join(
            "%x" % sum((1 << (3 - j)) for j in range(4) if sig[i + j] > 0)
            for i in range(0, len(sig), 4)),
    }
    return Observation("eyes", source, sha256_hex(data), feats), sig
