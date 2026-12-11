# Extension Architecture

Sits beside, not inside, 5-Senses. Dependency direction is one-way: nothing here imports the host.

```
host repo (read-only)           five_senses_ext (this package)
body_of_secrets/  ──files/CLI──  compression  eyes  ears
                                      \         |     /
                                       core.provenance (Observation, hash-chained log)
                                       tools.repo_guard / tools.baseline
```

## Parity contract mapping

| Contract row | How this package honours it |
|---|---|
| Classical reasoning with no LLM | No LLM code exists here. |
| Archive / Memory intact | Never opened or written. |
| Expert rules | Observations carry `observed-unverified`; no rule-producing API (tested). |
| Truth status | Every output tagged; log is tamper-evident. |
| Compression deterministic, no false claims | Integer-only model; `ratio()` counts real stored bytes; raw fallback. |
| Eyes/Ears optional, separately qualified | Separate package; removable without effect on host. |
| Provider boundary | Not touched. |
| Offline default | Test runs with `socket.socket` disabled. |

## Evidence checklist (from BASELINE_NOTES) for this package

Source: this tree. Dependencies: none beyond CPython >= 3.10. Network: none. Functional tests: `tests/test_all.py` (20). Failure tests: corrupt/truncated codec input, bad images, bad WAV, tampered log. Provenance: all code original to this package.

## Codec format

`5SBC | mode u8 (0 raw, 1 CM) | length u32 BE | crc32 u32 BE | payload`. Model: 5 hashed context tables (orders 0–4, 2^18 16-bit probabilities each), per-partial-byte mixer weight sets, lpaq-style integer squash/stretch, 12-bit probabilities into a 32-bit carry-less binary arithmetic coder.
