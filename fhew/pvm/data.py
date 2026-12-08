"""Turn programs into the lossy streams the checker and the proposer train on.

:func:`sense_stream` runs a true channel sequence through a :class:`fhew.sensor.SensorModel`
and returns the reduced log-emission matrix plus the clean-channel map the verifier and
``ProgramHypothesis`` consume. :func:`program_dataset` draws programs from the grammar
prior (:func:`fhew.pvm.dsl.sample_program`), senses each, and emits
``(features, target_tokens)`` pairs for supervised pretraining and ``(features, program,
log_e, clean)`` tuples for REINFORCE -- the proposer reads the detection-mask features,
the checker reads ``log_e`` / ``clean``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fhew.channels import ChannelSet
from fhew.pvm import dsl
from fhew.sensor import SensorModel


def sense_stream(true_channels, sensor: SensorModel, channels: ChannelSet,
                 rng: np.random.Generator, *, start_slot: int = 0):
    """``(log_e [T, M], clean {slot: channel})`` for a true channel sequence."""
    obs = sensor.observe([int(c) for c in true_channels], channels, rng,
                         start_slot=start_slot)
    T, M = len(obs), channels.size
    log_e = np.empty((T, M))
    clean: dict = {}
    for i, o in enumerate(obs):
        log_e[i] = sensor.emission_loglikelihood(o)
        if len(o.detections) == 1:
            clean[i] = int(o.detections[0].channel)
    return log_e, clean


def mask_features(log_e: np.ndarray) -> np.ndarray:
    """Per-slot input for the proposer: ``[detection mask (M) | empty flag | n_det/M]``.

    The mask is recovered exactly from the reduced emission -- a detected channel carries
    the larger of the emission's two values -- so the proposer reads only what the bank
    already computes (information parity), never the true channel.
    """
    T, M = log_e.shape
    # a channel is "detected" when its reduced emission is above the per-slot midpoint
    hi = log_e.max(axis=1, keepdims=True)
    lo = log_e.min(axis=1, keepdims=True)
    mid = 0.5 * (hi + lo)
    mask = (log_e > mid) & (hi > lo + 1e-9)
    n = mask.sum(axis=1, keepdims=True)
    empty = (n == 0).astype(np.float64)
    feat = np.concatenate([mask.astype(np.float64), empty, n / M], axis=1)
    return feat


@dataclass
class Example:
    feat: np.ndarray          # (T, M + 2) detection-mask features
    tokens: list              # target program token ids (teacher forcing)
    program: dsl.Program
    log_e: np.ndarray         # (T, M) reduced emission (for the checker)
    clean: dict               # slot -> channel


def program_dataset(n: int, M: int, vocab: dsl.Vocab, sensor: SensorModel,
                    channels: ChannelSet, rng: np.random.Generator, *, length: int = 64,
                    kinds=("rec", "lfsr", "lcg"), lfsr_max_len: int = 16,
                    max_monomial: int = 5, seed_len: int = 6) -> list:
    """``n`` training examples drawn from the grammar prior and sensed.

    Each program is rolled out from a random seed, sensed, and kept only if its longest
    clean run is long enough to pin the program (so the target is actually recoverable
    from the stream); rejected draws are resampled.
    """
    from fhew.pvm.verify import _longest_clean_run

    out = []
    tries = 0
    while len(out) < n and tries < 40 * n:
        tries += 1
        kind = rng.choice(kinds)
        prog = dsl.sample_program(M, rng, kind=kind, lfsr_max_len=lfsr_max_len,
                                  max_monomial=max_monomial)
        seed = [int(rng.integers(0, M)) for _ in range(seed_len)]
        true = prog.rollout(seed, length)
        log_e, clean = sense_stream(true, sensor, channels, rng)
        run = _longest_clean_run(clean)
        if run is None or len(run[1]) < prog.warmup + 1:
            continue
        out.append(Example(feat=mask_features(log_e), tokens=dsl.encode(prog, vocab),
                           program=prog, log_e=log_e, clean=clean))
    return out
