"""Provenance records and a tamper-evident, append-only observation log.

Observations from Eyes/Ears carry source, content hash and an epistemic status.
They are *candidates for review*; nothing here can create an Expert rule.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

TRUTH_OBSERVED = "observed-unverified"
_GENESIS = "0" * 64


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class Observation:
    sense: str                      # "eyes" | "ears"
    source: str                     # file name / URI supplied by the caller
    content_sha256: str             # hash of the raw input bytes
    features: Dict[str, Any]
    truth_status: str = TRUTH_OBSERVED
    created: float = field(default_factory=time.time)
    tool_version: str = "five_senses_ext/0.1.0"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ObservationLog:
    """JSON-lines log where each entry commits to the previous one (hash chain)."""

    def __init__(self, path: str):
        self.path = path

    def _entries(self) -> List[Dict[str, Any]]:
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                return [json.loads(line) for line in fh if line.strip()]
        except FileNotFoundError:
            return []

    @staticmethod
    def _digest(prev: str, obs: Dict[str, Any]) -> str:
        body = json.dumps(obs, sort_keys=True, separators=(",", ":"))
        return sha256_hex((prev + body).encode("utf-8"))

    def append(self, obs: Observation) -> str:
        entries = self._entries()
        prev = entries[-1]["entry_hash"] if entries else _GENESIS
        record = obs.to_dict()
        entry_hash = self._digest(prev, record)
        line = json.dumps({"prev": prev, "entry_hash": entry_hash, "obs": record},
                          sort_keys=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        return entry_hash

    def verify(self) -> Optional[int]:
        """Return None if the chain is intact, else the 0-based index of the first bad entry."""
        prev = _GENESIS
        for i, e in enumerate(self._entries()):
            if e["prev"] != prev or e["entry_hash"] != self._digest(prev, e["obs"]):
                return i
            prev = e["entry_hash"]
        return None

    def __len__(self) -> int:
        return len(self._entries())
