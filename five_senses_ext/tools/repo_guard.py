"""Proof that the host repository was not touched.

`snapshot` hashes every file (excluding .git) into a manifest stored OUTSIDE the
repo. `verify` re-hashes and reports modified / added / removed paths. Read-only
with respect to the repository.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, List

SKIP_DIRS = {".git"}


def _hash_tree(root: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    root = os.path.abspath(root)
    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if d not in SKIP_DIRS)
        for fn in sorted(fns):
            p = os.path.join(dp, fn)
            if os.path.islink(p):
                out[os.path.relpath(p, root)] = "symlink:" + os.readlink(p)
                continue
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            out[os.path.relpath(p, root)] = h.hexdigest()
    return out


def snapshot(repo: str, manifest_path: str) -> int:
    if os.path.commonpath([os.path.abspath(repo), os.path.abspath(manifest_path)]) == os.path.abspath(repo):
        raise ValueError("manifest must be stored outside the repository")
    m = _hash_tree(repo)
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(m, fh, indent=1, sort_keys=True)
    return len(m)


def verify(repo: str, manifest_path: str) -> Dict[str, List[str]]:
    with open(manifest_path, "r", encoding="utf-8") as fh:
        before = json.load(fh)
    now = _hash_tree(repo)
    return {
        "modified": sorted(p for p in before if p in now and before[p] != now[p]),
        "added": sorted(p for p in now if p not in before),
        "removed": sorted(p for p in before if p not in now),
    }
