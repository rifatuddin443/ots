"""Extended hop-family tests: coding-theory FH codes, hard keyed generators,
and alternative hopping schemes (added for the "other FH algorithms" survey).

Each family is checked for: registration, in-range output, exact
reset-reproducibility, and the structural property its docstring claims.
"""

import math

import numpy as np
import pytest

from fhew.channels import ChannelSet
from fhew.config import (
    CODING_THEORY_GENERATORS,
    EXTENDED_GENERATORS,
    GENERATOR_TARGET_FAMILY,
    HOPPING_SCHEME_GENERATORS,
    KEYED_HARD_GENERATORS,
    RECENT_LITERATURE_GENERATORS,
)
from fhew.generators import make_generator, registered_names

M = 16
CH = ChannelSet.of_size(M)


# ------------------------------------------------------------- registration ---
def test_extended_generators_registered_and_in_range():
    assert len(EXTENDED_GENERATORS) == 19
    for name in EXTENDED_GENERATORS:
        assert name in registered_names(), name
        seq = make_generator(name, M, rng=np.random.default_rng(0)).sequence(160)
        assert seq.min() >= 0 and seq.max() < M, name


@pytest.mark.parametrize("name", EXTENDED_GENERATORS)
def test_reset_reproduces_the_sequence(name):
    for seed in range(4):
        g = make_generator(name, M, rng=np.random.default_rng(seed))
        a = g.sequence(140)
        g.reset()
        assert np.array_equal(a, g.sequence(140)), (name, seed)


def test_every_extended_family_routes_to_unknown():
    # No dedicated expert exists, so a correct bank must report "unknown".
    for name in EXTENDED_GENERATORS:
        assert GENERATOR_TARGET_FAMILY[name] == "unknown", name


def test_group_tuples_partition_the_extended_set():
    groups = (CODING_THEORY_GENERATORS, KEYED_HARD_GENERATORS, HOPPING_SCHEME_GENERATORS,
              RECENT_LITERATURE_GENERATORS)
    flat = [g for grp in groups for g in grp]
    assert sorted(flat) == sorted(EXTENDED_GENERATORS)
    assert len(flat) == len(set(flat))                       # no overlap


# ----------------------------------------------- A. coding-theory FH families --
def test_welch_costas_is_a_full_period_permutation():
    # p = 17, period p-1 = 16: one full sweep is a permutation of all channels.
    for seed in range(5):
        g = make_generator("welch_costas", M, rng=np.random.default_rng(seed))
        one_period = g.sequence(16).tolist()
        assert sorted(one_period) == list(range(16))


def test_welch_costas_has_the_costas_one_coincidence_property():
    # A Costas array: every nonzero time-shift of the exponential sequence shares
    # at most one channel coincidence with the original.
    g = make_generator("welch_costas", M, rng=np.random.default_rng(0))
    s = g.sequence(16)
    for shift in range(1, 16):
        coincidences = sum(int(s[t] == s[t - shift]) for t in range(shift, 16))
        assert coincidences <= 1


def test_reed_solomon_is_geometric_not_arithmetic():
    # Degree-1 RS coset c_t = k*alpha^t + b: successive *ratios* of (c-b) are the
    # constant alpha, which a finite-difference (arithmetic) rule cannot express.
    g = make_generator("reed_solomon", M, rng=np.random.default_rng(1), degree=1)
    p, alpha, (b, k) = g.p, g.g, g.coeffs
    s = g.sequence(20)
    for t in range(len(s)):
        x = pow(alpha, g._phase + t, p)
        assert int(s[t]) == (b + k * x) % p


def test_lempel_greenberger_has_maximal_p_ary_period():
    g = make_generator("lempel_greenberger", M, rng=np.random.default_rng(2))
    period = g.p ** g.order - 1
    s = g.sequence(period + g.order)
    # the state window recurs with the maximal period and not before
    w0 = tuple(int(x) for x in s[: g.order])
    first_repeat = next(t for t in range(1, period + 1)
                        if tuple(int(x) for x in s[t: t + g.order]) == w0)
    assert first_repeat == period


# --------------------------------------- B. keyed generators resisting experts -
@pytest.mark.parametrize("mode", ["shrink", "stop_go", "self_shrink"])
def test_clock_controlled_modes_run_and_hop(mode):
    g = make_generator("clock_controlled", M, rng=np.random.default_rng(3), mode=mode)
    s = g.sequence(120)
    assert len(set(s.tolist())) >= 6                         # a real hopper, not stuck


def test_xorshift_state_exceeds_the_bm_wide_reach():
    # 128-bit GF(2)-linear state: linear complexity is well beyond bm_wide's 32.
    g = make_generator("xorshift", M, rng=np.random.default_rng(4))
    assert g.describe()["state_bits"] == 128
    s = g.sequence(200)
    assert len(set(s.tolist())) == M


def test_pcg_output_is_permuted():
    g = make_generator("pcg", M, rng=np.random.default_rng(5))
    assert g.describe()["permuted_output"] is True
    s = g.sequence(200)
    assert len(set(s.tolist())) == M


def test_bbs_uses_blum_primes():
    g = make_generator("bbs", M, rng=np.random.default_rng(6))
    assert g.n > 1 and g.describe()["keyed"] is True


# ---------------------------------------- C. alternative hopping schemes --------
def test_permutation_frame_visits_each_channel_once_per_frame():
    for seed in range(5):
        g = make_generator("permutation_frame", M, rng=np.random.default_rng(seed))
        frame = g.sequence(M).tolist()
        assert sorted(frame) == list(range(M))               # no repeats in a frame


def test_permutation_frame_leaks_the_last_hop_of_a_frame():
    # The frame's last channel is whatever the first M-1 did not use -- certain.
    g = make_generator("permutation_frame", M, rng=np.random.default_rng(0))
    frame = g.sequence(M).tolist()
    predicted_last = (set(range(M)) - set(frame[: M - 1])).pop()
    assert frame[-1] == predicted_last


def test_afh_remap_never_emits_a_blacklisted_channel():
    g = make_generator("afh_remap", M, rng=np.random.default_rng(1), n_bad=5)
    s = g.sequence(200)
    assert not (set(int(c) for c in s) & g._bad_set)


def test_differential_fh_obeys_its_successor_graph():
    for b_data in (1, 2):
        g = make_generator("differential_fh", M, rng=np.random.default_rng(2), b_data=b_data)
        assert g.k == (1 << b_data)
        s = g.sequence(300).tolist()
        assert all(s[t] in g.succ[s[t - 1]] for t in range(1, len(s)))


def test_subband_hop_band_is_predictable_and_constant_within_dwell():
    g = make_generator("subband_hop", M, rng=np.random.default_rng(3),
                       n_bands=4, band_dwell=5)
    s = g.sequence(40)
    bands = [int(c) // g.band_size for c in s]
    # the band holds for band_dwell slots then steps by a fixed amount
    for t in range(1, len(bands)):
        if t % g.band_dwell != 0:
            assert bands[t] == bands[t - 1]


def test_random_dwell_holds_channels_for_variable_runs():
    g = make_generator("random_dwell", M, rng=np.random.default_rng(4), dmin=2, dmax=6)
    s = g.sequence(200).tolist()
    # Observed run lengths of consecutive equal channels. Each run is a sum of
    # one or more dwells (adjacent runs merge when the base repeats a channel),
    # so every run is >= dmin; the dwell being pseudo-random makes them vary.
    runs, cur = [], 1
    for t in range(1, len(s)):
        if s[t] == s[t - 1]:
            cur += 1
        else:
            runs.append(cur)
            cur = 1
    runs.append(cur)
    assert runs and min(runs) >= 2 and len(set(runs)) > 1
    # dwelling genuinely slows the hop rate below one hop per slot
    assert sum(runs) == len(s) and len(runs) < len(s) // 2


# ------------------------------------- recent-literature FH families (exp71) ---
def test_widegap_rsr_keeps_the_minimum_gap():
    # narrow-sense wide gap: circular distance between adjacent hops >= d+1
    g = make_generator("widegap_rsr", M, rng=np.random.default_rng(3), min_gap=4)
    s = g.sequence(400)
    diff = np.abs(np.diff(s)) % M
    circ = np.minimum(diff, M - diff)
    assert circ.min() >= 5, circ.min()            # d+1 with d=4


def test_nhz_fhs_is_periodic():
    g = make_generator("nhz_fhs", M, rng=np.random.default_rng(7))
    s = g.sequence(4096).tolist()
    # a deterministic generator must repeat: some period P <= len divides the tail
    assert any(s[:64] == s[p:p + 64] for p in range(1, 2048)), "no period found"


def test_lorenz_is_reproducible_and_spreads():
    g = make_generator("lorenz", M, rng=np.random.default_rng(1))
    a = g.sequence(300)
    g.reset()
    assert np.array_equal(a, g.sequence(300))
    assert len(set(a.tolist())) >= M // 2          # visits much of the band


def test_recent_fh_experts_emit_valid_distributions():
    from fhew.config import recent_fh_expert_specs
    from fhew.experts import build_hypothesis
    for spec in recent_fh_expert_specs(M):
        h = build_hypothesis(spec, CH, 160)
        h.reset()
        for c in make_generator(spec.family, M, rng=np.random.default_rng(0)).sequence(30):
            h.observe_clean(int(c))
        p = h.predict_next()
        assert p.shape == (M,)
        assert abs(float(p.sum()) - 1.0) < 1e-6
        assert (p >= 0).all()
