"""Config dataclasses, YAML loading, and bank builders (design rule 5).

Everything runs from config files with fixed seeds so results regenerate. A
config is a plain dict (loaded from YAML); the builders here turn it into the
runtime objects. The same builders back the programmatic API the experiments
use, so a YAML config and a Python call produce identical banks.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import yaml

from fhew.channels import ChannelSet
from fhew.experts import HypothesisBank
from fhew.experts import H0Hypothesis
from fhew.experts import HypothesisSpec, build_hypothesis
from fhew.likelihood import make_emission
from fhew.sensor import SensorModel
from fhew.stopping import make_stopping_rule


# --------------------------------------------------------------- default banks
def default_bank_specs(n_channels: int, *, lfsr_lengths=(5, 6, 7),
                       weak_keyspace=256, lcg_seed_max=2048,
                       include_markov=True) -> list[HypothesisSpec]:
    """The standard conference bank: LFSR, weak-seed, LCG (+ Markov).

    These are the generator families the reconnaissance prior supplies. H_0 is
    added separately by the bank builder. Ranges are deliberately bounded (the
    recce prior); a true generator outside them should route to H_0.
    """
    specs = [
        HypothesisSpec("lfsr", "lfsr", "deterministic", grid={"length": list(lfsr_lengths)}),
        HypothesisSpec("weak_seed", "weak_seed", "deterministic",
                       grid={"keyspace": weak_keyspace}),
        HypothesisSpec("lcg", "lcg", "deterministic", grid={"seed_max": lcg_seed_max}),
    ]
    if include_markov:
        specs.append(HypothesisSpec("markov", "markov", "markov", options={"alpha": 1.0}))
    return specs


# Canonical filtered-LFSR family the recce prior supplies to the correlation
# attack; episodes of 'filtered_lfsr' in the coverage experiments use the same
# (length, filter_taps) so the attack can enumerate the register state.
CORRELATION_FILTER_TAPS = (0, 1, 2, 3, 4, 5, 6)
CORRELATION_LFSR_LENGTH = 9


#: expert families whose trajectories need a power-of-two channel count
POWER_OF_TWO_FAMILIES = frozenset({"lfsr", "filtered_lfsr"})


def is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def identification_bank_specs(n_channels: int, *, lfsr_lengths=(5, 6, 7),
                              weak_keyspace=256, lcg_seed_max=1024) -> list[HypothesisSpec]:
    """One best expert per generator family -- the full identifiable bank.

    A clean partition for MSPRT identification across every family the thesis
    bank covers (paper Section 5): algebraic/state-filtered LFSR recovery, LCG
    seed search and algebraic LCG cryptanalysis, weak-seed search, the
    correlation attack on a filtered LFSR, parametric chaos ID, and the Markov /
    context-mixing predictors. H_0 is added by the builder.
    """
    return [
        HypothesisSpec("lfsr", "lfsr", "deterministic", grid={"length": list(lfsr_lengths)}),
        HypothesisSpec("filtered_lfsr", "filtered_lfsr", "deterministic",
                       grid={"length": [CORRELATION_LFSR_LENGTH],
                             "filter_taps": [CORRELATION_FILTER_TAPS]}),
        HypothesisSpec("lcg", "lcg", "deterministic", grid={"seed_max": lcg_seed_max}),
        HypothesisSpec("lcg_full", "lcg_full", "lcg_crypto"),
        HypothesisSpec("weak_seed", "weak_seed", "deterministic",
                       grid={"keyspace": weak_keyspace}),
        HypothesisSpec("chaos", "logistic", "chaos_id"),
        HypothesisSpec("markov", "markov", "markov", options={"alpha": 1.0}),
    ]


def full_bank_specs(n_channels: int, *, lfsr_lengths=(5, 6, 7),
                    weak_keyspace=256, lcg_seed_max=1024) -> list[HypothesisSpec]:
    """Every expert in the thesis bank, including redundant ones per family.

    Used for the expert-coverage confusion matrix, where it matters which
    *expert* fires for each generator (e.g. plain Berlekamp-Massey vs the
    gap-robust state-filtered variant, both targeting an LFSR).
    """
    return [
        HypothesisSpec("bm", "lfsr", "bm", options={"max_length": max(lfsr_lengths)}),
        HypothesisSpec("state_filtered_bm", "lfsr", "deterministic",
                       grid={"length": list(lfsr_lengths)}),
        HypothesisSpec("correlation_attack", "filtered_lfsr", "deterministic",
                       grid={"length": [CORRELATION_LFSR_LENGTH],
                             "filter_taps": [CORRELATION_FILTER_TAPS]}),
        HypothesisSpec("lcg_seed_search", "lcg", "deterministic", grid={"seed_max": lcg_seed_max}),
        HypothesisSpec("lcg_cryptanalysis", "lcg_full", "lcg_crypto"),
        HypothesisSpec("seed_search", "weak_seed", "deterministic",
                       grid={"keyspace": weak_keyspace}),
        HypothesisSpec("chaos_id", "logistic", "chaos_id"),
        HypothesisSpec("phase_space", "logistic", "phase_space"),
        HypothesisSpec("markov", "markov", "markov", options={"alpha": 1.0}),
        HypothesisSpec("context_mixing", "markov", "context_mixing"),
        HypothesisSpec("behaviour", "markov", "behaviour"),
        HypothesisSpec("barrage", "none", "barrage"),
    ]


def prediction_expert_specs(n_channels: int, *, lfsr_lengths=(5, 6, 7),
                            weak_keyspace=256, lcg_seed_max=1024,
                            max_order: int = 4, structured: bool = True,
                            beam_keyspace: int = 2 ** 18,
                            max_lag: int = 64, max_period: int = 128, extended: bool = True,
                            subband_n_bands: int = 4, any_modulus: bool = False,
                            neural: str | None = None,
                            neural_pretrain: dict | None = None) -> list[HypothesisSpec]:
    """Experts for the Fixed-Share **next-channel predictor** (thesis §4.2).

    The identification experts (one per known family) plus a *training-free universal
    predictor* and the model-free fallbacks, so the next-channel prediction keeps
    working on a generator the bank has no dedicated expert for ("if a new algo
    is used, still predict the next channel"). The universal `context_mixing`
    expert is a variable-order Markov mixture: it recovers in-context regularity
    (including higher-order rules a first-order Markov expert misses), `phase_space`
    carries unseen chaotic dynamics, and `barrage` is the uniform floor for the
    genuinely unpredictable (keyed CSPRNG).

    With ``structured=True`` (the default) five experts widen coverage to the
    structured sequence types: `rule_search` (arithmetic, polynomial, linear /
    nonlinear recurrences, lookup tables up to period ``max_lag`` and their
    hybrids), `seed_beam_*` (weak-seed and truncated-LCG secrets anywhere in a
    ``beam_keyspace`` / full-modulus keyspace) and `bm_wide` (LFSRs and other
    GF(2)-linear generators up to length 32). Two exact filters cover what recorded
    drones turned out to do (exp47) and hold their lock when a third of the clean slots
    are ghosts: `sweep` (a constant step, wrapped or reflected at the band edges) and
    `cycle` (any table that repeats within ``max_period`` hops).

    With ``extended=True`` (the default) three more structural experts cover the
    extended survey families with no identification expert: `pary_bm` (GF(p)
    linear-recurrence recovery, for p-ary m-sequences such as Lempel-Greenberger),
    `without_replacement` (per-frame permutation hoppers, which leak the frame's
    last hop), and `subband` (two-level band prediction). Each degrades to the
    uniform floor on a source it does not match, so Fixed-Share simply downweights
    it there.

    The LFSR experts exist only for a power-of-two channel count and are left out otherwise.

    ``any_modulus=True`` is for when ``n_channels`` is only a guess or an upper bound: rule
    search then also tries constant steps of any modulus from half of ``n_channels`` up to one
    more than it, with one value optionally skipped (Experiment 46). Off by default.

    ``neural`` (``"gru"``, ``"transformer"`` or ``"mamba2"``) adds the pretrained
    neural next-hop expert (:class:`~fhew.experts.NeuralPredictorHypothesis`) as one
    more mixture member; ``neural_pretrain`` overrides its
    :class:`~fhew.neural.PretrainConfig`. Off by default, so the default predictor
    stays training-free.
    """
    specs = identification_bank_specs(
        n_channels, lfsr_lengths=lfsr_lengths, weak_keyspace=weak_keyspace,
        lcg_seed_max=lcg_seed_max)
    if not is_power_of_two(n_channels):         # register experts read log2 M bits per hop
        specs = [x for x in specs if x.family not in POWER_OF_TWO_FAMILIES]
    specs += [
        HypothesisSpec("context_mixing", "markov", "context_mixing",
                       options={"max_order": max_order}),
        HypothesisSpec("phase_space", "logistic", "phase_space"),
    ]
    if structured:
        specs += [
            HypothesisSpec("rule_search", "structured", "rule_search",
                           options={"max_lag": max_lag, "any_modulus": any_modulus}),
            HypothesisSpec("seed_beam_weak", "weak_seed", "seed_beam",
                           options={"family": "weak_seed", "keyspace": beam_keyspace}),
            HypothesisSpec("seed_beam_lcg", "lcg", "seed_beam", options={"family": "lcg"}),
            HypothesisSpec("sweep", "structured", "sweep"),
            HypothesisSpec("cycle", "structured", "cycle", options={"max_period": max_period}),
        ]
        if is_power_of_two(n_channels):             # BM reads channel bits
            specs.append(HypothesisSpec("bm_wide", "lfsr", "bm_adaptive",
                                        options={"max_length": 32}))
    if extended:
        specs += [
            HypothesisSpec("pary_bm", "lempel_greenberger", "pary_bm",
                           options={"max_order": 3}),
            HypothesisSpec("without_replacement", "permutation_frame", "without_replacement"),
            HypothesisSpec("subband", "subband_hop", "subband",
                           options={"n_bands": subband_n_bands}),
        ]
    if neural:
        specs.append(HypothesisSpec("neural", "any", "neural",
                                    options={"arch": neural,
                                             "pretrain": dict(neural_pretrain or {})}))
    specs.append(HypothesisSpec("barrage", "none", "barrage"))
    return specs


def recent_fh_expert_specs(n_channels: int) -> list[HypothesisSpec]:
    """Opt-in experts for the recent-literature FH families (exp71).

    Two dedicated experts, kept OUT of the default predictor because the measured
    lift on a short lossy engagement is within noise (the families resist
    training-free prediction by construction -- see exp71):

    * ``local_continuity`` -- a smooth-trajectory (local linear extrapolation)
      forecaster for continuous chaotic FH (Lorenz); helps on a clean/strong
      sensor where the quantised trajectory stays smooth, but a missed hop breaks
      the extrapolation (the alignment problem of exp60), so it does not beat the
      phase-space / context path in the lossy mixture.
    * ``widegap_set`` -- a gap-aware predictor for wide-gap / RSR FHS: it learns
      the minimum gap and predicts the valid *set*. The exact next hop is random
      within that set by construction (top-1 ceiling ~1/|valid set|), so this
      helps the prediction *set*, not top-1.

    Exposed so exp71 and downstream users can add them explicitly; the default
    bank stays training-free and unpadded.
    """
    return [
        HypothesisSpec("local_continuity", "lorenz", "local_continuity",
                       options={"win": 4, "min_sigma": 0.7}),
        HypothesisSpec("widegap_set", "widegap_rsr", "widegap_set"),
    ]


#: which generator family each expert label targets (for coverage scoring)
EXPERT_TARGET_FAMILY = {
    "lfsr": "lfsr", "bm": "lfsr", "state_filtered_bm": "lfsr",
    "filtered_lfsr": "filtered_lfsr", "correlation_attack": "filtered_lfsr",
    "lcg": "lcg", "lcg_seed_search": "lcg",
    "lcg_full": "lcg_full", "lcg_cryptanalysis": "lcg_full",
    "weak_seed": "weak_seed", "seed_search": "weak_seed",
    "chaos": "chaos", "chaos_id": "chaos", "phase_space": "chaos",
    "markov": "markov", "context_mixing": "markov", "behaviour": "markov",
    "rule_search": "structured", "seed_beam_weak": "weak_seed",
    "seed_beam_lcg": "lcg", "bm_wide": "lfsr", "neural": "markov",
    "pary_bm": "unknown", "without_replacement": "unknown", "subband": "unknown",
    "sweep": "structured", "cycle": "structured",
    "barrage": "unknown", "H0": "unknown",
}

#: the family a correct system should report for each true generator
GENERATOR_TARGET_FAMILY = {
    "lfsr": "lfsr", "filtered_lfsr": "filtered_lfsr", "lcg": "lcg", "lcg_full": "lcg_full",
    "weak_seed": "weak_seed", "markov": "markov",
    "logistic": "chaos", "tent": "chaos", "henon": "chaos",
    "csprng": "unknown",
    # "new algorithm" families: no dedicated expert, so identification routes to
    # unknown; they exist to test next-channel *prediction*, not identification.
    "lagged_fib": "unknown", "quadratic_cg": "unknown", "sine_map": "unknown",
    # held out of EVERY expert (wide hidden state + nonlinear output): expected to
    # route to unknown AND predict near the 1/M floor under a training-free bank.
    "pcg": "unknown", "xoshiro": "unknown", "mersenne": "unknown", "minstd": "unknown",
    # structured sequence families: predicted by rule search, not identified
    "arithmetic": "structured", "polynomial": "structured", "linear_rec": "structured",
    "nonlinear_rec": "structured", "lookup_table": "structured",
    "hybrid_sum": "structured", "hybrid_switch": "structured", "noisy_rule": "structured",
}

#: "new algorithm" generators with no dedicated identification expert, used by the
#: prediction benchmark. `lagged_fib`/`quadratic_cg`/`sine_map` carry exploitable
#: low-order / chaotic structure the mixture can still learn; `pcg`/`xoshiro` are
#: held out of EVERY expert (see generators.py) and are the honest hard cases.
NEW_ALGORITHM_GENERATORS = ("lagged_fib", "quadratic_cg", "sine_map")

#: held out of rule search, BM and the context model too (wide hidden state +
#: nonlinear output) - expected near-chance prediction for a training-free bank.
HELD_OUT_HARD_GENERATORS = ("pcg", "xoshiro", "mersenne", "minstd")


def universal_only_expert_specs(n_channels: int, *, max_order: int = 4) -> list[HypothesisSpec]:
    """The *training-free universal* predictor alone: no per-family identification
    expert, no rule search, no seed beam, no Berlekamp-Massey.

    Just the variable-order context-mixing model, the phase-space (chaos) carrier
    and the uniform `barrage` floor. Use this to report what the universal path
    predicts on its own, with every leak to a dedicated/algebraic expert closed
    (the honest "zero prior knowledge" number behind the prediction claim).
    """
    return [
        HypothesisSpec("context_mixing", "markov", "context_mixing",
                       options={"max_order": max_order}),
        HypothesisSpec("phase_space", "logistic", "phase_space"),
        HypothesisSpec("barrage", "none", "barrage"),
    ]

#: structured sequence families covered by the rule-search expert (exp19)
STRUCTURED_GENERATORS = ("arithmetic", "polynomial", "linear_rec", "nonlinear_rec",
                         "lookup_table", "hybrid_sum", "hybrid_switch", "noisy_rule")

# ---- extended "other frequency-hopping algorithm" families -------------------
# Three groups of additional emitters with no dedicated identification expert, so
# a correct bank routes each to "unknown" (H_0). They stress next-channel
# *prediction* and the cryptanalysis experts rather than identification.

#: classic coding-theory FH sequence families (Welch-Costas, Reed-Solomon,
#: p-ary Lempel-Greenberger m-sequences)
CODING_THEORY_GENERATORS = ("welch_costas", "reed_solomon", "lempel_greenberger")

#: keyed generators built to resist the current cryptanalysis experts
KEYED_HARD_GENERATORS = ("geffe", "clock_controlled", "xorshift", "pcg",
                         "inversive_cg", "mwc", "bbs")

#: hopping *schemes* that change the mechanism rather than the PRNG
HOPPING_SCHEME_GENERATORS = ("permutation_frame", "afh_remap", "differential_fh",
                             "uncoordinated_fh", "subband_hop", "random_dwell")

#: recent-literature FH families (2026-2027): Lorenz chaotic FH (HT-HMM hop
#: prediction), wide-gap RSR FHS and deterministic NHZ/LHZ FHS. None has a
#: dedicated identification expert, so a correct bank routes each to "unknown";
#: they exist to test next-channel *prediction* on the newest published schemes
#: (see docs and reports/OTS_citation_map.md).
RECENT_LITERATURE_GENERATORS = ("lorenz", "widegap_rsr", "nhz_fhs")

#: everything added in the extended survey, in one tuple
EXTENDED_GENERATORS = (CODING_THEORY_GENERATORS + KEYED_HARD_GENERATORS
                       + HOPPING_SCHEME_GENERATORS + RECENT_LITERATURE_GENERATORS)

# None has a dedicated expert, so identification should report "unknown".
GENERATOR_TARGET_FAMILY.update({g: "unknown" for g in EXTENDED_GENERATORS})


def specs_from_list(items: list[dict]) -> list[HypothesisSpec]:
    out = []
    for it in items:
        out.append(HypothesisSpec(
            label=it["label"], family=it["family"], kind=it.get("kind", "deterministic"),
            grid=it.get("grid", {}), max_particles=it.get("max_particles", 8192),
            options=it.get("options", {}),
        ))
    return out


def build_bank(
    channels: ChannelSet,
    horizon: int,
    sensor: SensorModel,
    specs: list[HypothesisSpec] | None = None,
    *,
    h0_mode: str = "uniform",
    h0_floor_kind: str = "uniform",
    stopping: dict | None = None,
    emission: dict | None = None,
    prior: np.ndarray | None = None,
    h0_prior_floor: float = 0.15,
    min_clean: int = 0,
    null_margin: float = 0.0,
    floor_families: frozenset[str] | set[str] | None = None,
) -> HypothesisBank:
    """Assemble a bank from specs + runtime settings.

    ``emission`` selects the sensor-aware method or the naive baseline;
    ``stopping`` selects MSPRT or the e-process. Making both switches part of the
    builder is what keeps the ablation one codebase.
    """
    if specs is None:
        specs = default_bank_specs(channels.size)
    emission = emission or {"kind": "sensor_aware"}
    stopping = stopping or {"kind": "msprt", "delta": 0.05}

    emit = make_emission(sensor=sensor, **emission)
    stop = make_stopping_rule(**stopping)
    h0 = H0Hypothesis(channels, mode=h0_mode, floor=h0_floor_kind)
    hyps = [build_hypothesis(s, channels, horizon) for s in specs]
    return HypothesisBank(channels, h0, hyps, emission=emit, stopping=stop,
                          prior=prior, h0_floor=h0_prior_floor, min_clean=min_clean,
                          null_margin=null_margin, floor_families=floor_families)


def aligned_specs(specs: list[HypothesisSpec], model) -> list[HypothesisSpec]:
    """Swap every enumeration expert for its alignment-marginalised twin.

    ``model`` is an :class:`fhew.align.AlignmentModel`. Per-slot experts (H_0, Markov,
    the context learners) read no hop index, so they are returned unchanged; only the
    ``deterministic`` experts, whose trajectories are indexed by hop, are aligned.
    """
    out = []
    for s in specs:
        if s.kind == "deterministic":
            s = replace(s, kind="aligned_deterministic",
                        options={**s.options, "alignment": model.as_dict()})
        out.append(s)
    return out


def in_bank_labels(specs: list[HypothesisSpec]) -> set[str]:
    return {s.label for s in specs} | {"unknown"}


# ------------------------------------------------------------------- YAML load
def load_yaml(path: str | Path) -> dict:
    with Path(path).open() as fh:
        return yaml.safe_load(fh)


@dataclass
class ExperimentConfig:
    """Top-level experiment config (sensor sweeps, adversaries, seeds)."""

    name: str
    n_channels: int = 16
    window: int = 100
    seeds: int = 30
    p_d_grid: list[float] = field(default_factory=lambda: [1.0, 0.9, 0.8, 0.7, 0.6, 0.5])
    p_fa_grid: list[float] = field(default_factory=lambda: [0.0, 0.01, 0.02, 0.05, 0.1])
    adversaries: list[dict] = field(default_factory=list)
    bank: dict = field(default_factory=dict)
    output_dir: str = "results"
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        d = load_yaml(path)
        known = {f for f in cls.__dataclass_fields__}
        extra = {k: v for k, v in d.items() if k not in known}
        init = {k: v for k, v in d.items() if k in known}
        return cls(**init, extra=extra)

    def channels(self) -> ChannelSet:
        return ChannelSet.of_size(self.n_channels)

    def bank_specs(self) -> list[HypothesisSpec]:
        if self.bank.get("specs"):
            return specs_from_list(self.bank["specs"])
        return default_bank_specs(self.n_channels,
                                  include_markov=self.bank.get("include_markov", True))
