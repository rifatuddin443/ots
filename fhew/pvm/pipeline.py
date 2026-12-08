"""The Propose -> Verify -> Mix loop and the experts it produces.

:func:`discover_programs` runs a proposer (or any callable that returns candidate
programs, so the loop is testable without ``torch``) over a stream, verifies the
candidates, and keeps the distinct survivors ranked by checked log-likelihood.
:func:`build_mixture_with_programs` adds them to a Fixed-Share mixture as
:class:`~fhew.pvm.verify.ProgramHypothesis` experts, so a verified program competes with
the hand-built bank under Fixed-Share's ``log N`` regret bound.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fhew.channels import ChannelSet
from fhew.pvm.dsl import Program, Vocab, encode
from fhew.pvm.verify import ProgramHypothesis, VerifyResult, verify


@dataclass
class Discovery:
    program: Program
    result: VerifyResult
    label: str


def _program_label(prog: Program, vocab: Vocab) -> str:
    if prog.kind == "rec":
        body = ",".join(str(c) for c in list(prog.coeffs) + [prog.const])
        return f"pvm:rec({body})"
    if prog.kind == "lfsr":
        return f"pvm:lfsr(L={prog.length},taps={prog.taps})"
    return f"pvm:lcg(a={prog.mult},c={prog.incr})"


def discover_programs(propose, log_e: np.ndarray, clean: dict, M: int, *,
                      k: int = 16, margin: float = 0.05, max_keep: int = 3,
                      vocab: Vocab | None = None) -> list:
    """Propose ``k`` candidates, verify them, return up to ``max_keep`` distinct survivors.

    ``propose(log_e, clean, k)`` returns candidate :class:`Program` objects -- a trained
    :meth:`fhew.pvm.propose.Proposer.propose`, or an enumerative / random fallback. Ranked
    by mean checked log-likelihood ratio, deduplicated by rolled-out token sequence.
    """
    vocab = vocab or Vocab(M)
    cands = propose(log_e, clean, k=k)
    kept, seen = [], set()
    for prog in cands:
        res = verify(prog, log_e, clean, margin=margin)
        if not res.passed:
            continue
        key = tuple(encode(prog, vocab))
        if key in seen:
            continue
        seen.add(key)
        kept.append(Discovery(prog, res, _program_label(prog, vocab)))
    kept.sort(key=lambda d: d.result.mean_llr, reverse=True)
    return kept[:max_keep]


def program_experts(discoveries, channels: ChannelSet) -> list:
    """``ProgramHypothesis`` experts for a list of :class:`Discovery` survivors."""
    return [ProgramHypothesis(d.label, channels, d.program) for d in discoveries]


def build_mixture_with_programs(channels: ChannelSet, base_experts, discoveries, *,
                                sensor=None, emission=None, labels=None, **mixture_kw):
    """A :class:`fhew.experts.FixedShareMixture` of ``base_experts`` plus the survivors."""
    from fhew.experts import FixedShareMixture

    prog_experts = program_experts(discoveries, channels)
    experts = list(base_experts) + prog_experts
    base_labels = list(labels) if labels is not None else [
        getattr(h, "label", f"expert{i}") for i, h in enumerate(base_experts)]
    all_labels = base_labels + [d.label for d in discoveries]
    return FixedShareMixture(channels, experts, sensor=sensor, emission=emission,
                             labels=all_labels, **mixture_kw)
