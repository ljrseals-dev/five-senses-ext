# five-senses-ext

Additive, standalone, stdlib-only extension for 5-Senses. It **never imports or modifies** `body_of_secrets`; your repository stays byte-for-byte untouched. It is built against the architecture package (`5-Senses-architecture.zip`) and its parity contract.

| Gap named in the architecture package | Delivered here |
|---|---|
| Byte compression: no arithmetic/range coder, no neural byte codec (issue #28) | `compression/` — 32-bit binary arithmetic coder + integer logistic-mixing model (orders 0–4). Integer-only, so bit-identical everywhere. Falls back to raw storage when modelling doesn't help; CRC-checked. |
| Eyes: placeholder | `eyes/` — Netpbm decode, luma, box resize, Sobel edge density, brightness centroid, bipolar signatures, self-contained Hopfield recall. |
| Ears: placeholder | `ears/` — WAV decode, FFT, spectral features, autocorrelation pitch, note events, MIDI (SMF type 0) and ABC export. |
| Provenance / truth status | `core/` — `Observation` (always `observed-unverified`) + hash-chained append-only log. No API can turn an observation into an Expert rule. |
| Stream 0: freeze baseline | `tools/baseline.py` — read-only record of git HEAD, dirty state, pyproject, console scripts, package inventory, optional test run. |
| "Don't touch my code" | `tools/repo_guard.py` — SHA-256 manifest kept outside the repo; `verify` reports modified/added/removed. |

## Use

```
pip install .            # or: python -m five_senses_ext ...
five-senses-ext guard-snapshot /path/to/5-Senses /tmp/before.json
five-senses-ext baseline /path/to/5-Senses /tmp/baseline.json   # add --run-tests if desired
five-senses-ext compress in.bin out.5sbc && five-senses-ext decompress out.5sbc back.bin
five-senses-ext see photo.ppm --log obs.jsonl
five-senses-ext hear take.wav --midi take.mid --abc take.abc --log obs.jsonl
five-senses-ext recognize probe.ppm cat=cat.ppm dog=dog.ppm
five-senses-ext guard-verify /path/to/5-Senses /tmp/before.json  # exit 1 if anything changed
```

Tests: `python -m unittest discover -s tests`

## Limits (stated plainly)

- Written without access to the repo source. Integration is by **files and CLI** (MIDI/ABC out, JSON observations), not by importing host classes. Wiring into `body_of_secrets` would need edits there, which you ruled out.
- Compression is for general bytes; it is slow (pure Python, roughly 30 KB/s) and not a replacement for zstd/xz at scale.
- Ears is monophonic; Eyes does measurement, not object recognition. Neither claims to "understand" content.
- `baseline --run-tests` executes the repo's own test suite. It suppresses bytecode and pytest cache, but run `guard-verify` afterwards to confirm.
