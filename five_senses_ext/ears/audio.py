"""Classical Ears: WAV analysis, monophonic pitch tracking, note events, MIDI/ABC export.

Stdlib only. Pitch is found by normalised autocorrelation (monophonic material).
Outputs go to the Music subsystem through *files* (SMF / ABC), so nothing in the
host repository is imported or altered.
"""
from __future__ import annotations

import cmath
import io
import math
import struct
import wave
from typing import Dict, List, Tuple

from ..core.provenance import Observation, sha256_hex

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


class AudioError(ValueError):
    pass


def read_wav(data: bytes) -> Tuple[int, List[float]]:
    """Return (sample_rate, mono samples in [-1, 1]). 8/16/24/32-bit PCM."""
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            ch, sw, sr, n = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
            if wf.getcomptype() != "NONE":
                raise AudioError("compressed WAV not supported")
            raw = wf.readframes(n)
    except (wave.Error, EOFError) as e:
        raise AudioError("invalid WAV: %s" % e) from e
    if sw not in (1, 2, 3, 4):
        raise AudioError("unsupported sample width")
    vals: List[float] = []
    step = ch * sw
    for off in range(0, len(raw) - step + 1, step):
        acc = 0.0
        for c in range(ch):
            b = raw[off + c * sw: off + (c + 1) * sw]
            if sw == 1:
                v = (b[0] - 128) / 128.0
            elif sw == 3:
                v = int.from_bytes(b, "little", signed=True) / 8388608.0
            else:
                v = int.from_bytes(b, "little", signed=True) / float(1 << (8 * sw - 1))
            acc += v
        vals.append(acc / ch)
    return sr, vals


def fft(x: List[complex]) -> List[complex]:
    n = len(x)
    if n & (n - 1):
        raise ValueError("fft length must be a power of two")
    a = list(x)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    size = 2
    while size <= n:
        w = cmath.exp(-2j * math.pi / size)
        for s in range(0, n, size):
            t = 1 + 0j
            for k in range(size // 2):
                u, v = a[s + k], a[s + k + size // 2] * t
                a[s + k], a[s + k + size // 2] = u + v, u - v
                t *= w
        size <<= 1
    return a


def _pitch(frame: List[float], sr: int, fmin: float = 50.0, fmax: float = 1500.0) -> float:
    n = len(frame)
    lo, hi = int(sr / fmax), min(int(sr / fmin), n - 1)
    e0 = sum(v * v for v in frame)
    if e0 <= 1e-9 or lo >= hi:
        return 0.0
    best, best_lag = 0.0, 0
    corr = []
    for lag in range(lo, hi + 1):
        c = sum(frame[i] * frame[i + lag] for i in range(n - lag)) / e0
        corr.append(c)
        if c > best:
            best, best_lag = c, lag
    if best < 0.5:
        return 0.0
    # take the first strong local maximum (avoids octave-down errors)
    thresh = 0.9 * best
    for k in range(1, len(corr) - 1):
        if corr[k] >= thresh and corr[k] >= corr[k - 1] and corr[k] >= corr[k + 1]:
            best_lag = lo + k
            break
    return sr / best_lag


def frame_features(samples: List[float], sr: int, win: int = 2048, hop: int = 1024) -> List[Dict[str, float]]:
    out = []
    hann = [0.5 - 0.5 * math.cos(2 * math.pi * i / (win - 1)) for i in range(win)]
    for start in range(0, max(0, len(samples) - win + 1), hop):
        fr = samples[start:start + win]
        rms = math.sqrt(sum(v * v for v in fr) / win)
        zcr = sum(1 for i in range(1, win) if (fr[i - 1] < 0) != (fr[i] < 0)) / win
        spec = fft([complex(v * h) for v, h in zip(fr, hann)])[: win // 2]
        mags = [abs(c) for c in spec]
        tot = sum(mags)
        centroid = (sum(i * m for i, m in enumerate(mags)) / tot) * sr / win if tot > 0 else 0.0
        out.append({"t": start / sr, "rms": rms, "zcr": zcr, "centroid_hz": centroid,
                    "pitch_hz": _pitch(fr[: win // 2 + 512 if win >= 1024 else win], sr)
                    if rms > 0.01 else 0.0})
    return out


def _midi(freq: float) -> int:
    return int(round(69 + 12 * math.log2(freq / 440.0)))


def detect_notes(frames: List[Dict[str, float]], hop_s: float, min_frames: int = 2) -> List[Dict[str, float]]:
    """Merge consecutive frames of equal MIDI pitch into note events."""
    notes: List[Dict[str, float]] = []
    cur = None
    for fr in frames + [{"t": 0.0, "pitch_hz": 0.0}]:
        m = _midi(fr["pitch_hz"]) if fr["pitch_hz"] > 0 else None
        if cur and m == cur["midi"]:
            cur["frames"] += 1
        else:
            if cur and cur["frames"] >= min_frames:
                notes.append({"midi": cur["midi"], "name": NOTE_NAMES[cur["midi"] % 12] + str(cur["midi"] // 12 - 1),
                              "start_s": cur["start"], "dur_s": cur["frames"] * hop_s})
            cur = {"midi": m, "start": fr["t"], "frames": 1} if m is not None else None
    return notes


def observe_audio(data: bytes, source: str) -> Tuple[Observation, List[Dict[str, float]]]:
    sr, samples = read_wav(data)
    if len(samples) < 2048:
        raise AudioError("audio shorter than one analysis window")
    frames = frame_features(samples, sr)
    notes = detect_notes(frames, 1024 / sr)
    voiced = [f for f in frames if f["pitch_hz"] > 0]
    feats = {
        "sample_rate": sr, "duration_s": round(len(samples) / sr, 4),
        "rms": round(math.sqrt(sum(v * v for v in samples) / len(samples)), 6),
        "peak": round(max(abs(v) for v in samples), 6),
        "mean_centroid_hz": round(sum(f["centroid_hz"] for f in frames) / len(frames), 2),
        "voiced_fraction": round(len(voiced) / len(frames), 4),
        "note_count": len(notes),
        "notes": [{**n, "start_s": round(n["start_s"], 4), "dur_s": round(n["dur_s"], 4)} for n in notes],
    }
    return Observation("ears", source, sha256_hex(data), feats), notes


def _vlq(v: int) -> bytes:
    out = [v & 0x7F]
    v >>= 7
    while v:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    return bytes(reversed(out))


def notes_to_midi(notes: List[Dict[str, float]], bpm: int = 120, ppq: int = 480) -> bytes:
    """Standard MIDI File, type 0, one track."""
    tick = lambda s: int(round(s * bpm / 60.0 * ppq))
    events = []
    for n in notes:
        on = tick(n["start_s"])
        events.append((on, 1, bytes([0x90, n["midi"], 80])))
        events.append((max(on + 1, tick(n["start_s"] + n["dur_s"])), 0, bytes([0x80, n["midi"], 0])))
    events.sort(key=lambda e: (e[0], e[1]))
    track = bytearray(b"\x00\xff\x51\x03" + (60_000_000 // bpm).to_bytes(3, "big"))
    last = 0
    for t, _, msg in events:
        track += _vlq(t - last) + msg
        last = t
    track += b"\x00\xff\x2f\x00"
    return b"MThd" + struct.pack(">IHHH", 6, 0, 1, ppq) + b"MTrk" + struct.pack(">I", len(track)) + bytes(track)


def notes_to_abc(notes: List[Dict[str, float]], title: str = "Heard", bpm: int = 120) -> str:
    """Minimal ABC (L:1/8). Rests are not inferred; durations quantised to 1/8 notes."""
    eighth = 30.0 / bpm
    body = []
    for n in notes:
        m = n["midi"]
        name = ["C", "^C", "D", "^D", "E", "F", "^F", "G", "^G", "A", "^A", "B"][m % 12]
        octv = m // 12 - 1
        if octv >= 5:
            name = name.lower() + "'" * (octv - 5)
        elif octv < 4:
            name = name + "," * (4 - octv)
        d = max(1, int(round(n["dur_s"] / eighth)))
        body.append(name + (str(d) if d > 1 else ""))
    return "X:1\nT:%s\nM:4/4\nL:1/8\nQ:1/4=%d\nK:C\n%s\n" % (title, bpm, " ".join(body))
