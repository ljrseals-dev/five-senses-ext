"""Self-contained Hopfield associative memory for bipolar image signatures.

Independent of the host repo's own Hopfield (parity contract: host classical
neural demos stay untouched). Integer weights; asynchronous recall in fixed
order, so results are deterministic.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple


class SignatureMemory:
    def __init__(self):
        self.n: Optional[int] = None
        self.w: List[List[int]] = []
        self.labels: Dict[str, List[int]] = {}

    def learn(self, label: str, pattern: List[int]) -> None:
        if any(v not in (1, -1) for v in pattern):
            raise ValueError("pattern must be bipolar (+1/-1)")
        if self.n is None:
            self.n = len(pattern)
            self.w = [[0] * self.n for _ in range(self.n)]
        elif len(pattern) != self.n:
            raise ValueError("pattern length mismatch")
        for i in range(self.n):
            pi, row = pattern[i], self.w[i]
            for j in range(self.n):
                if i != j:
                    row[j] += pi * pattern[j]
        self.labels[label] = list(pattern)

    def _settle(self, state: List[int], max_sweeps: int = 20) -> List[int]:
        s = list(state)
        for _ in range(max_sweeps):
            changed = False
            for i in range(self.n):
                a = sum(wij * sj for wij, sj in zip(self.w[i], s))
                v = 1 if a > 0 else (-1 if a < 0 else s[i])
                if v != s[i]:
                    s[i], changed = v, True
            if not changed:
                break
        return s

    def recall(self, probe: List[int]) -> Tuple[Optional[str], int, List[int]]:
        """Return (nearest label, Hamming distance of settled state, settled state)."""
        if not self.labels:
            return None, 0, list(probe)
        if len(probe) != self.n:
            raise ValueError("probe length mismatch")
        settled = self._settle(probe)
        best, bd = None, self.n + 1
        for label in sorted(self.labels):
            d = sum(1 for a, b in zip(settled, self.labels[label]) if a != b)
            if d < bd:
                best, bd = label, d
        return best, bd, settled
