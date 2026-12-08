"""Propose -> Verify -> Mix: a neural program synthesiser for the hop generator.

A Transformer *proposes* candidate generator programs (LFSR taps, recurrence
coefficients, LCG parameters) from the detection-mask stream; the exact ``(P_d, P_fa)``
likelihood *verifies* each one; survivors are *mixed* into the Fixed-Share bank as new
experts. The proposer (``propose``) needs ``torch``; the DSL (``dsl``), the checker
(``verify``) and the mixing (``pipeline``) are numpy-only.
"""

from fhew.pvm import data, dsl, pipeline, verify

__all__ = ["dsl", "verify", "data", "pipeline"]
