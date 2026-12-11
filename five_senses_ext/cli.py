from __future__ import annotations

import argparse
import json
import sys

from .compression import compress, decompress
from .core.provenance import ObservationLog
from .ears import observe_audio, notes_to_midi, notes_to_abc
from .eyes import observe_image, SignatureMemory
from .tools import repo_guard, baseline


def _read(p: str) -> bytes:
    with open(p, "rb") as fh:
        return fh.read()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="five-senses-ext", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compress"); c.add_argument("src"); c.add_argument("dst")
    d = sub.add_parser("decompress"); d.add_argument("src"); d.add_argument("dst")
    s = sub.add_parser("see", help="describe a PGM/PPM image")
    s.add_argument("image"); s.add_argument("--log")
    h = sub.add_parser("hear", help="analyse a WAV file")
    h.add_argument("wav"); h.add_argument("--midi"); h.add_argument("--abc"); h.add_argument("--log")
    r = sub.add_parser("recognize", help="nearest stored image signature")
    r.add_argument("probe"); r.add_argument("known", nargs="+", help="label=path.ppm ...")
    g1 = sub.add_parser("guard-snapshot"); g1.add_argument("repo"); g1.add_argument("manifest")
    g2 = sub.add_parser("guard-verify"); g2.add_argument("repo"); g2.add_argument("manifest")
    b = sub.add_parser("baseline", help="Stream 0 baseline record (read-only)")
    b.add_argument("repo"); b.add_argument("out"); b.add_argument("--run-tests", action="store_true")

    a = ap.parse_args(argv)
    if a.cmd == "compress":
        raw = _read(a.src); out = compress(raw)
        open(a.dst, "wb").write(out)
        print("%d -> %d bytes (%.1f%%)" % (len(raw), len(out), 100.0 * len(out) / max(1, len(raw))))
    elif a.cmd == "decompress":
        open(a.dst, "wb").write(decompress(_read(a.src)))
    elif a.cmd == "see":
        obs, _ = observe_image(_read(a.image), a.image)
        if a.log: ObservationLog(a.log).append(obs)
        print(json.dumps(obs.to_dict(), indent=2))
    elif a.cmd == "hear":
        obs, notes = observe_audio(_read(a.wav), a.wav)
        if a.log: ObservationLog(a.log).append(obs)
        if a.midi: open(a.midi, "wb").write(notes_to_midi(notes))
        if a.abc: open(a.abc, "w").write(notes_to_abc(notes))
        print(json.dumps(obs.to_dict(), indent=2))
    elif a.cmd == "recognize":
        mem = SignatureMemory()
        for kv in a.known:
            label, _, path = kv.partition("=")
            mem.learn(label, observe_image(_read(path), path)[1])
        label, dist, _ = mem.recall(observe_image(_read(a.probe), a.probe)[1])
        print(json.dumps({"nearest": label, "hamming_distance": dist, "of_bits": mem.n,
                          "truth_status": "observed-unverified"}))
    elif a.cmd == "guard-snapshot":
        print("%d files hashed" % repo_guard.snapshot(a.repo, a.manifest))
    elif a.cmd == "guard-verify":
        res = repo_guard.verify(a.repo, a.manifest)
        print(json.dumps(res, indent=2))
        return 0 if not any(res.values()) else 1
    elif a.cmd == "baseline":
        baseline.write_record(baseline.freeze(a.repo, a.run_tests), a.out)
        print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
