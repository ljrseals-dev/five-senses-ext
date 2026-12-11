"""Stream 0 helper: freeze the 5-Senses baseline, read-only.

Records: git HEAD/branch/dirty state, pyproject metadata and console scripts,
package inventory, and (optionally) test/lint results. Test runs use
PYTHONDONTWRITEBYTECODE and `-p no:cacheprovider` to avoid writing into the
repo; run `repo_guard verify` afterwards to confirm nothing changed.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional


def _run(cmd: List[str], cwd: str, env: Optional[dict] = None, timeout: int = 900) -> Dict[str, Any]:
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=env)
        return {"cmd": cmd, "returncode": p.returncode,
                "stdout_tail": p.stdout[-4000:], "stderr_tail": p.stderr[-2000:]}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"cmd": cmd, "returncode": None, "error": str(e)}


def _git(repo: str, *args: str) -> Optional[str]:
    r = _run(["git", "-c", "core.fsmonitor=false", *args], repo, timeout=60)
    return r["stdout_tail"].strip() if r.get("returncode") == 0 else None


def _pyproject(repo: str) -> Dict[str, Any]:
    path = os.path.join(repo, "pyproject.toml")
    if not os.path.exists(path):
        return {"present": False}
    try:
        import tomllib  # 3.11+
        with open(path, "rb") as fh:
            d = tomllib.load(fh)
    except Exception as e:  # missing tomllib or malformed file
        return {"present": True, "parse_error": str(e)}
    proj = d.get("project", {})
    return {"present": True, "name": proj.get("name"), "version": proj.get("version"),
            "requires_python": proj.get("requires-python"),
            "dependencies": proj.get("dependencies", []),
            "optional_extras": sorted(proj.get("optional-dependencies", {})),
            "console_scripts": proj.get("scripts", {})}


def _packages(repo: str) -> Dict[str, int]:
    pkg = os.path.join(repo, "body_of_secrets")
    out: Dict[str, int] = {}
    if not os.path.isdir(pkg):
        return out
    for dp, dns, fns in os.walk(pkg):
        dns[:] = [d for d in dns if d != "__pycache__"]
        py = sum(1 for f in fns if f.endswith(".py"))
        if py:
            out[os.path.relpath(dp, repo)] = py
    return dict(sorted(out.items()))


def freeze(repo: str, run_tests: bool = False) -> Dict[str, Any]:
    repo = os.path.abspath(repo)
    rec: Dict[str, Any] = {
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "repo": repo,
        "git": {"head": _git(repo, "rev-parse", "HEAD"),
                "branch": _git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(_git(repo, "status", "--porcelain"))},
        "pyproject": _pyproject(repo),
        "packages": _packages(repo),
    }
    if run_tests:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        rec["tests"] = _run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], repo, env)
    return rec


def write_record(rec: Dict[str, Any], out_path: str) -> None:
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=2, sort_keys=True)
