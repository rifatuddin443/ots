"""Propose -> Verify -> Mix: the DSL, the exact checker, the mixing, and the proposer.

The DSL / checker / pipeline tests are numpy-only; the proposer tests are skipped where
``torch`` is not installed (the Propose stage is the only part that needs it)."""

import numpy as np
import pytest

from fhew.channels import ChannelSet
from fhew.pvm import dsl, data
from fhew.pvm.pipeline import discover_programs, program_experts
from fhew.pvm.verify import ProgramHypothesis, verify
from fhew.sensor import Detection, Observation, SensorModel

M = 16
CH = ChannelSet.of_size(M)
SENSOR = SensorModel(0.98, 0.005)
VOCAB = dsl.Vocab(M)


def _obs(channel, t=0):
    dets = () if channel is None else (Detection(t, int(channel)),)
    return Observation(slot=t, detections=dets, n_channels=M)


@pytest.mark.parametrize("kind", ["rec", "lfsr", "lcg"])
def test_encode_decode_round_trip_and_rollout(kind):
    rng = np.random.default_rng(0)
    for _ in range(100):
        p = dsl.sample_program(M, rng, kind=kind)
        q = dsl.decode(dsl.encode(p, VOCAB), VOCAB, M)
        a = p.rollout([1, 2, 3, 4, 5], 40)
        b = q.rollout([1, 2, 3, 4, 5], 40)
        assert np.array_equal(a, b)
        assert a.min() >= 0 and a.max() < M


def test_decode_rejects_malformed_tokens():
    with pytest.raises(dsl.DecodeError):
        dsl.decode([VOCAB.stoi["coef=3"]], VOCAB, M)          # no kind
    with pytest.raises(dsl.DecodeError):
        dsl.decode([VOCAB.stoi["kind=rec"], VOCAB.eos], VOCAB, M)   # missing coeffs


def test_recurrence_matches_a_real_lagged_fibonacci():
    from fhew.generators import make_generator
    g = make_generator("lagged_fib", M, rng=np.random.default_rng(3), lag=2, seed_state=(1, 4))
    true = g.sequence(50)
    prog = dsl.Recurrence(M=M, coeffs=(1, 1, 0, 0, 0), const=0)
    roll = prog.rollout(true[:3], 50)
    assert np.array_equal(roll[3:], true[3:])                 # exact deterministic match


def test_verify_accepts_the_true_program_and_rejects_wrong_ones():
    rng = np.random.default_rng(1)
    acc = rej = 0
    for _ in range(80):
        p = dsl.sample_program(M, rng)
        true = p.rollout([int(rng.integers(0, M)) for _ in range(6)], 80)
        log_e, clean = data.sense_stream(true, SENSOR, CH, rng)
        if verify(p, log_e, clean).passed:
            acc += 1
        q = dsl.sample_program(M, rng)
        if not verify(q, log_e, clean).passed:
            rej += 1
    assert acc >= 72                                          # true program almost always passes
    assert rej >= 72                                          # a random other one almost never does


def test_verify_rejects_structure_free_streams():
    """The checker's guarantee: no program is accepted on a CSPRNG stream (precision ~1)."""
    from fhew.generators import make_generator
    rng = np.random.default_rng(0)
    false_accept = 0
    for s in range(20):
        true = make_generator("csprng", M, rng=np.random.default_rng(7 + s)).sequence(80)
        log_e, clean = data.sense_stream(true, SENSOR, CH, np.random.default_rng(s))
        for _ in range(40):                                   # 40 random candidate programs
            p = dsl.sample_program(M, rng)
            false_accept += int(verify(p, log_e, clean).passed)
    assert false_accept == 0


def test_program_hypothesis_predicts_once_locked():
    prog = dsl.Recurrence(M=M, coeffs=(1, 1, 0, 0, 0), const=0)
    true = prog.rollout([0, 3, 7], 60)
    log_e, clean = data.sense_stream(true, SENSOR, CH, np.random.default_rng(2))
    h = ProgramHypothesis("p", CH, prog)
    h.reset()
    correct = n = 0
    for t in range(len(true)):
        pred = h.predict_next()
        h.step(log_e[t])
        h.observe_clean(clean.get(t))
        if t > 12:
            n += 1
            correct += int(np.argmax(pred) == true[t])
    assert correct / n > 0.95                                 # a locked program is a point mass


def test_program_hypothesis_matches_reference_rollforward_with_gaps():
    """ProgramHypothesis reproduces the program's own rollout across missed detections."""
    prog = dsl.Recurrence(M=M, coeffs=(3, 0, 0, 0, 0), const=5)   # c_t = 3 c_{t-1} + 5
    rng = np.random.default_rng(4)
    true = prog.rollout([2, 0, 0], 60)
    # a lossy stream: drop ~30% of detections, no false alarms, so clean slots are exact
    log_e = np.full((60, M), np.log((1 - 0.7) / (1 - 0.0) + 1e-9))
    clean = {}
    for t, c in enumerate(true):
        if rng.random() < 0.7:
            log_e[t] = np.log(1e-9)
            log_e[t, c] = 0.0
            clean[t] = int(c)
    h = ProgramHypothesis("p", CH, prog)
    h.reset()
    preds = []
    for t in range(60):
        preds.append(int(np.argmax(h.predict_next())))
        h.step(log_e[t])
        h.observe_clean(clean.get(t))
    # once locked, every prediction equals the program's deterministic channel
    hits = sum(int(preds[t] == true[t]) for t in range(40, 60))
    assert hits >= 18


def test_pipeline_discovers_and_mixes_with_a_fallback_proposer():
    """The Propose->Verify->Mix loop works end-to-end without torch (random proposer)."""
    from fhew.experts import ContextMixingHypothesis, FixedShareMixture
    prog = dsl.Recurrence(M=M, coeffs=(1, 0, 0, 0, 0), const=3)    # arithmetic step 3
    true = prog.rollout([0], 90)
    log_e, clean = data.sense_stream(true, SENSOR, CH, np.random.default_rng(0))

    def oracle_propose(log_e, clean, k=8):                         # a proposer that knows it
        rng = np.random.default_rng(0)
        cands = [dsl.sample_program(M, rng, kind="rec") for _ in range(k - 1)]
        return [prog] + cands

    disc = discover_programs(oracle_propose, log_e, clean, M, k=8)
    assert disc and any(d.program.coeffs == (1, 0, 0, 0, 0) for d in disc)
    experts = [ContextMixingHypothesis("u", CH)] + program_experts(disc, CH)
    mix = FixedShareMixture(CH, experts, sensor=SENSOR,
                            labels=["u"] + [d.label for d in disc])
    mix.reset()
    correct = n = 0
    for t in range(len(true)):
        pred = mix.predict()
        row = log_e[t]
        mask = row > 0.5 * (row.max() + row.min())
        ds = tuple(Detection(t, int(c)) for c in np.flatnonzero(mask)) if row.max() > row.min() else ()
        if t > 20:
            n += 1
            correct += int(np.argmax(pred) == true[t])
        mix.update(Observation(slot=t, detections=ds, n_channels=M))
    assert correct / n > 0.9                                       # the mixed program carries it


def test_mask_features_recover_the_clean_channel():
    true = np.array([3, 7, 1, 10, 4])
    log_e, clean = data.sense_stream(true, SensorModel(1.0, 0.0), CH, np.random.default_rng(0))
    feat = data.mask_features(log_e)
    assert feat.shape == (5, M + 2)
    for t in range(5):
        assert int(np.argmax(feat[t, :M])) == true[t]


# ------------------------------------------------------------------ torch-only
from fhew.pvm.propose import have_torch


@pytest.mark.skipif(not have_torch(), reason="the Propose stage needs torch")
def test_proposer_supervised_then_reinforce_runs_and_proposes():
    from fhew.pvm.propose import Proposer
    rng = np.random.default_rng(0)

    def sampler(nn, r):
        return data.program_dataset(nn, M, VOCAB, SENSOR, CH, r, kinds=("rec",),
                                    max_monomial=3, length=48)

    train = sampler(200, rng)
    P = Proposer(M, VOCAB, seed=0, d_model=48, nhead=4, layers=2, ff=96)
    loss = P.fit_supervised(train, epochs=2, batch=64, lr=3e-3)
    assert loss[-1] < loss[0]                                      # it learns something
    log = P.fit_reinforce(sampler=sampler, steps=4, batch=16, lr=3e-4)
    assert len(log) == 4 and all("mean_reward" in r for r in log)
    e = train[0]
    progs = P.propose(e.log_e, e.clean, k=6)
    assert all(isinstance(p, dsl.Program) for p in progs)         # decodable candidates
