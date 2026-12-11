"""five_senses_ext: standalone, stdlib-only additions for 5-Senses.

Design contract (see docs/EXTENSION_ARCHITECTURE.md):
  * Never imports or modifies `body_of_secrets` (the host repository).
  * No network, no LLM, deterministic where claimed.
  * Outputs are provenance-tagged Observations, never Expert rules.
"""
__version__ = "0.1.0"
