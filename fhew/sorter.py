"""Layer 0: track-aware emitter sorting -- a graph-attention sorter over Kalman tracks.

Everything downstream of the sensor assumes **one** emitter per stream. With several
emitters present -- interleaved hoppers, or the coherent decoys of
:mod:`fhew.deception` -- the single stream is ill-posed: a near-always-on decoy that
runs a genuine LFSR embeds a real LFSR in the stream and defeats even the
none-of-the-above class (``exp27``, persistence ``p >= 0.7``). The fix the thesis
names (Section 3.2, and future work (d)/(e) in the thesis book) is to assign each
detection to an emitter *before* the bank sees it. This module does that.

**Scene.** :func:`simulate_scene` draws a multi-emitter engagement at the detection
level: every emitter runs its own hop generator and *moves* (bearing and received
power drift, tracks may cross), and every detection carries the features a direction-
finding ESM receiver reports -- bearing, power and an RF fingerprint (carrier-frequency
offset and turn-on rise time, :class:`FingerprintedDetection`), all with measurement
noise. False alarms carry random features. Decoys are separate transmitters: close in
bearing to the emitter they shadow, but with their own hardware fingerprint.

**Tracks.** Each track carries a constant-velocity Kalman filter on bearing and one on
power (they drift as a drone moves) and running estimates of its fingerprint (which
does not). A detection is scored against the track's *prediction* -- normalised
innovations, not raw distances -- so slow drift never breaks association.

**The network** (:class:`GATSorter`). Per slot, a bipartite graph links each detection
to each live track (local edges only: the track's last hit is a few slots old). Edge
features are the normalised innovations, the fingerprint residuals, the gap and the
track maturity. One graph-attention round lets every detection attend over its
candidate tracks and every track over its competing detections, so two detections
contending for one track are resolved jointly; a readout scores each edge plus a
"new track" option. Trained supervised on simulated scenes (teacher-forced tracks),
it *learns* the weighting the thesis asks for -- drift-robust fingerprint features up,
drifting bearing / power down. A greedy one-to-one assignment turns scores into
associations; unassigned detections start tentative tracks that are confirmed after a
few hits or dropped as clutter.

**Baselines** (Section 3.2): a tracker-only sorter (the same Kalman tracks, Mahalanobis
gating on bearing and power, no fingerprint, no network), a hand-weighted tracker that
gates on all features, and static hierarchical clustering of the detection features
(which has no notion of motion). With one emitter the sorter is an identity
pass-through, so it never hurts the base case.

Output: :meth:`SortResult.streams` -- one :class:`~fhew.sensor.Observation` stream per
confirmed track, ready for the bank / predictor exactly as before.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from fhew import nn
from fhew.channels import ChannelSet
from fhew.generators import Generator, make_generator
from fhew.sensor import Detection, Observation

CLUTTER_ID = -1


@dataclass(frozen=True)
class FingerprintedDetection(Detection):
    """A schema-v1 detection plus the RF fingerprint a sorter reads.

    ``cfo`` -- carrier-frequency offset (kHz), set by the transmitter's oscillator;
    ``rise`` -- turn-on rise time (us), set by its power amplifier. Both are stable for
    a given transmitter and differ between transmitters, which is what makes them the
    drift-robust association features. Everything that reads only ``channel`` (the
    whole bank) is unaffected.
    """

    cfo: Optional[float] = None
    rise: Optional[float] = None


# ------------------------------------------------------------------- scenes
@dataclass
class EmitterSpec:
    """One transmitter in a scene: hop generator, kinematics and fingerprint."""

    gen: Generator
    emitter_id: int
    bearing0: float               # degrees, in the receiver's sector (-60, 60)
    bearing_rate: float = 0.0     # degrees / slot
    bearing_accel: float = 0.0    # degrees / slot^2 (manoeuvre)
    power0: float = -60.0         # dBm
    power_rate: float = 0.0       # dB / slot
    cfo: float = 0.0              # kHz
    rise: float = 1.0             # us
    p_present: float = 1.0        # probability it radiates on a slot
    is_decoy: bool = False


@dataclass
class SceneConfig:
    """Sensor and measurement-noise settings for :func:`simulate_scene`."""

    p_d: float = 0.92
    p_fa: float = 0.01                # per channel per slot
    bearing_sigma: float = 1.5        # deg
    power_sigma: float = 1.5          # dB (fast fading)
    cfo_sigma: float = 0.35           # kHz
    rise_sigma: float = 0.04          # us
    sector: tuple[float, float] = (-60.0, 60.0)
    cfo_range: tuple[float, float] = (-6.0, 6.0)
    rise_range: tuple[float, float] = (0.4, 1.6)
    noise_power: tuple[float, float] = (-95.0, -75.0)


@dataclass
class Scene:
    observations: list[Observation]
    truth: list[dict]                 # per slot: {emitter_id: channel} (radiating only)
    emitters: list[EmitterSpec]
    channels: ChannelSet
    window: int

    def labels(self) -> list[list[int]]:
        """Per slot, the true emitter id of each detection (CLUTTER_ID for noise)."""
        return [[d.emitter_id if d.emitter_id is not None else CLUTTER_ID
                 for d in o.detections] for o in self.observations]


def simulate_scene(emitters: Sequence[EmitterSpec], channels: ChannelSet,
                   cfg: SceneConfig, window: int, rng: np.random.Generator) -> Scene:
    """Run every emitter's hop generator and kinematics; emit fingerprinted detections."""
    M = channels.size
    for e in emitters:
        e.gen.reset()
    obs, truth = [], []
    for t in range(window):
        dets: list[FingerprintedDetection] = []
        tr = {}
        occupied = set()
        for e in emitters:
            c = int(e.gen.next_channel())
            if rng.random() >= e.p_present:
                continue
            tr[e.emitter_id] = c
            occupied.add(c)
            if rng.random() >= cfg.p_d:
                continue
            b = e.bearing0 + e.bearing_rate * t + 0.5 * e.bearing_accel * t * t
            p = e.power0 + e.power_rate * t
            dets.append(FingerprintedDetection(
                slot=t, channel=c,
                bearing=float(b + rng.normal(0, cfg.bearing_sigma)),
                power=float(p + rng.normal(0, cfg.power_sigma)),
                cfo=float(e.cfo + rng.normal(0, cfg.cfo_sigma)),
                rise=float(e.rise + rng.normal(0, cfg.rise_sigma)),
                emitter_id=int(e.emitter_id)))
        if cfg.p_fa > 0:
            fa = rng.random(M) < cfg.p_fa
            for c in np.flatnonzero(fa):
                if int(c) in occupied:
                    continue
                dets.append(FingerprintedDetection(
                    slot=t, channel=int(c), bearing=float(rng.uniform(*cfg.sector)),
                    power=float(rng.uniform(*cfg.noise_power)),
                    cfo=float(rng.uniform(*cfg.cfo_range)),
                    rise=float(rng.uniform(*cfg.rise_range)), emitter_id=None))
        order = rng.permutation(len(dets))          # the receiver does not sort them
        obs.append(Observation(slot=t, detections=tuple(dets[i] for i in order),
                               n_channels=M))
        truth.append(tr)
    return Scene(obs, truth, list(emitters), channels, window)


def random_emitter(emitter_id: int, gen: Generator, rng: np.random.Generator,
                   cfg: SceneConfig, *, moving: bool = True) -> EmitterSpec:
    """A transmitter with a random position, motion and hardware fingerprint."""
    return EmitterSpec(
        gen=gen, emitter_id=emitter_id,
        bearing0=float(rng.uniform(cfg.sector[0] + 10, cfg.sector[1] - 10)),
        bearing_rate=float(rng.normal(0, 0.25)) if moving else 0.0,
        bearing_accel=float(rng.normal(0, 0.004)) if moving else 0.0,
        power0=float(rng.uniform(-70, -45)),
        power_rate=float(rng.normal(0, 0.05)) if moving else 0.0,
        cfo=float(rng.uniform(*cfg.cfo_range)), rise=float(rng.uniform(*cfg.rise_range)))


def decoy_of(real: EmitterSpec, emitter_id: int, gen: Generator, rng: np.random.Generator,
             cfg: SceneConfig, *, offset_deg: float = 4.0, p_present: float = 1.0,
             fingerprint_gap: float | None = None) -> EmitterSpec:
    """A towed / escorting decoy: shadows ``real`` a few degrees off, own hardware.

    ``fingerprint_gap`` (in units of the measurement noise) sets how different the
    decoy's oscillator and amplifier are; ``None`` draws an independent fingerprint.
    """
    if fingerprint_gap is None:
        cfo = float(rng.uniform(*cfg.cfo_range))
        rise = float(rng.uniform(*cfg.rise_range))
    else:
        ang = rng.uniform(0, 2 * np.pi)
        cfo = real.cfo + fingerprint_gap * cfg.cfo_sigma * np.cos(ang)
        rise = real.rise + fingerprint_gap * cfg.rise_sigma * np.sin(ang)
    return EmitterSpec(gen=gen, emitter_id=emitter_id,
                       bearing0=real.bearing0 + offset_deg * rng.choice([-1, 1]),
                       bearing_rate=real.bearing_rate, bearing_accel=real.bearing_accel,
                       power0=real.power0 + rng.normal(0, 2.0), power_rate=real.power_rate,
                       cfo=float(cfo), rise=float(rise), p_present=p_present,
                       is_decoy=True)


# ------------------------------------------------------------------- tracks
class _CVKalman:
    """Constant-velocity Kalman filter on one scalar (bearing or power)."""

    def __init__(self, z0: float, r: float, q: float):
        self.x = np.array([z0, 0.0])
        self.P = np.diag([r, 4.0 * q + 1.0])
        self.r, self.q = float(r), float(q)

    def predict(self, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
        F = np.array([[1.0, k], [0.0, 1.0]])
        G = np.array([[0.5 * k * k], [float(k)]])
        return F @ self.x, F @ self.P @ F.T + self.q * (G @ G.T)

    def innovation(self, z: float, k: int) -> tuple[float, float]:
        x, P = self.predict(k)
        return float(z - x[0]), float(P[0, 0] + self.r)

    def update(self, z: float, k: int) -> None:
        x, P = self.predict(k)
        S = P[0, 0] + self.r
        K = P[:, 0] / S
        self.x = x + K * (z - x[0])
        self.P = P - np.outer(K, P[0, :])


class Track:
    """A Kalman track over bearing + power with running fingerprint estimates."""

    _next_id = 0

    def __init__(self, det: FingerprintedDetection, cfg: SceneConfig):
        Track._next_id += 1
        self.id = Track._next_id
        self.cfg = cfg
        self.kb = _CVKalman(det.bearing, cfg.bearing_sigma ** 2, q=0.01)
        self.kp = _CVKalman(det.power, cfg.power_sigma ** 2, q=0.01)
        self.fp = np.array([det.cfo, det.rise], dtype=np.float64)
        self.fp_n = 1
        self.last_slot = det.slot
        self.first_slot = det.slot
        self.hits: list[FingerprintedDetection] = [det]

    @property
    def n_hits(self) -> int:
        return len(self.hits)

    def edge_features(self, det: FingerprintedDetection, slot: int) -> np.ndarray:
        """Normalised residuals of ``det`` against this track's prediction."""
        k = max(1, slot - self.last_slot)
        db, sb = self.kb.innovation(det.bearing, k)
        dp, sp = self.kp.innovation(det.power, k)
        sig = np.array([self.cfg.cfo_sigma, self.cfg.rise_sigma])
        fvar = sig ** 2 * (1.0 + 1.0 / self.fp_n)
        rf = (np.array([det.cfo, det.rise]) - self.fp) / np.sqrt(fvar)
        rb, rp = db / np.sqrt(sb), dp / np.sqrt(sp)
        v = np.array([rb, rp, rf[0], rf[1], abs(rb), abs(rp), abs(rf[0]), abs(rf[1]),
                      np.log1p(k - 1), min(self.n_hits, 10) / 10.0, 1.0])
        v[:8] = np.clip(v[:8], -12.0, 12.0)
        return v

    def update(self, det: FingerprintedDetection) -> None:
        k = max(1, det.slot - self.last_slot)
        self.kb.update(det.bearing, k)
        self.kp.update(det.power, k)
        self.fp_n += 1
        self.fp += (np.array([det.cfo, det.rise]) - self.fp) / self.fp_n
        self.last_slot = det.slot
        self.hits.append(det)


N_EDGE = 11


# ------------------------------------------------------------- the network
class _GATNet(nn.Module):
    """One graph-attention round on the bipartite detection-track graph.

    ``E`` (B, D, T, F) edge features with masks ``md`` (B, D) and ``mt`` (B, T).
    Returns logits (B, D, T+1): column 0 is "start a new track", 1..T the tracks.
    """

    def __init__(self, rng: np.random.Generator, hidden: int = 32):
        self.enc = nn.MLP([N_EDGE, hidden, hidden], rng)
        self.att_d = nn.Linear(hidden, 1, rng)       # detection attends over tracks
        self.att_t = nn.Linear(hidden, 1, rng)       # track attends over detections
        self.out = nn.MLP([3 * hidden, hidden, 1], rng)
        self.new = nn.MLP([hidden + 1, hidden, 1], rng)
        self.H = hidden

    def __call__(self, E: np.ndarray, md: np.ndarray, mt: np.ndarray) -> nn.Tensor:
        B, D, T, _ = E.shape
        H = self.H
        h = nn.relu(self.enc(nn.Tensor(E.astype(nn.DTYPE))))               # (B,D,T,H)
        neg = np.where(mt[:, None, :], 0.0, -1e9).astype(nn.DTYPE)          # (B,1,T)
        a = nn.softmax(self.att_d(h).reshape(B, D, T) + nn.Tensor(neg), axis=2)
        c = (h * a.reshape(B, D, T, 1)).sum(axis=2)                        # (B,D,H)
        negd = np.where(md[:, :, None], 0.0, -1e9).astype(nn.DTYPE)         # (B,D,1)
        b = nn.softmax(self.att_t(h).reshape(B, D, T) + nn.Tensor(negd), axis=1)
        d = (h * b.reshape(B, D, T, 1)).sum(axis=1)                        # (B,T,H)
        zero = nn.Tensor(np.zeros((B, D, T, H), dtype=nn.DTYPE))
        z = nn.concat([h, c.reshape(B, D, 1, H) + zero, d.reshape(B, 1, T, H) + zero],
                      axis=-1)
        s = self.out(z).reshape(B, D, T) + nn.Tensor(neg)
        has = nn.Tensor(mt.any(axis=1, keepdims=True)[:, :, None].repeat(D, 1)
                        .astype(nn.DTYPE))                                 # (B,D,1)
        s_new = self.new(nn.concat([c, has], axis=-1))                     # (B,D,1)
        return nn.concat([s_new, s], axis=2)


def _pad_graph(edges: list[np.ndarray], D_max: int, T_max: int):
    """Stack per-slot edge tensors (D_i, T_i, F) into padded arrays + masks."""
    B = len(edges)
    E = np.zeros((B, D_max, T_max, N_EDGE))
    md = np.zeros((B, D_max), dtype=bool)
    mt = np.zeros((B, T_max), dtype=bool)
    for i, e in enumerate(edges):
        d, t = e.shape[0], e.shape[1]
        E[i, :d, :t] = e
        md[i, :d] = True
        mt[i, :t] = True
    return E, md, mt


# -------------------------------------------------------------- the sorters
@dataclass
class SortResult:
    """Per-detection track assignments and the confirmed tracks."""

    assignments: list[list[int]]          # per slot, per detection: track id (0 = clutter)
    confirmed: list[int]                  # ids of confirmed tracks
    observations: list[Observation]
    n_channels: int

    def streams(self) -> dict[int, list[Observation]]:
        """One single-emitter observation stream per confirmed track."""
        out = {tid: [] for tid in self.confirmed}
        for o, assign in zip(self.observations, self.assignments):
            per = {tid: [] for tid in self.confirmed}
            for d, tid in zip(o.detections, assign):
                if tid in per:
                    per[tid].append(d)
            for tid in self.confirmed:
                out[tid].append(Observation(slot=o.slot, detections=tuple(per[tid]),
                                            n_channels=self.n_channels))
        return out


class _TrackingSorter:
    """Shared track management; subclasses implement :meth:`_scores`."""

    label = "tracker"

    def __init__(self, cfg: SceneConfig | None = None, *, confirm_hits: int = 3,
                 max_gap: int = 8, tentative_window: int = 5):
        self.cfg = cfg or SceneConfig()
        self.confirm_hits = int(confirm_hits)
        self.max_gap = int(max_gap)
        self.tentative_window = int(tentative_window)

    def _scores(self, dets, tracks, slot) -> np.ndarray:  # pragma: no cover - abstract
        """(D, T+1) association scores; column 0 = new track. Higher is better;
        ``-inf`` forbids an edge."""
        raise NotImplementedError

    def sort(self, observations: Sequence[Observation]) -> SortResult:
        tracks: list[Track] = []
        dead: list[Track] = []
        assignments = []
        for o in observations:
            t = o.slot
            # retire stale tracks: tentative ones that never matured, and lost ones
            keep = []
            for tr in tracks:
                stale = t - tr.last_slot > self.max_gap
                failed = (tr.n_hits < self.confirm_hits
                          and t - tr.first_slot > self.tentative_window)
                (dead if (stale or failed) else keep).append(tr)
            tracks = keep
            dets = [d for d in o.detections]
            assign = [0] * len(dets)
            if dets:
                S = self._scores(dets, tracks, t)                   # (D, T+1)
                taken_d, taken_t = set(), set()
                pairs = sorted(((S[i, j], i, j) for i in range(len(dets))
                                for j in range(S.shape[1]) if np.isfinite(S[i, j])),
                               reverse=True)
                new_for = []
                for s, i, j in pairs:
                    if i in taken_d:
                        continue
                    if j == 0:
                        taken_d.add(i)
                        new_for.append(i)
                    elif j not in taken_t:
                        taken_d.add(i)
                        taken_t.add(j)
                        tracks[j - 1].update(dets[i])
                        assign[i] = tracks[j - 1].id
                for i in range(len(dets)):
                    if i not in taken_d:
                        new_for.append(i)
                for i in new_for:
                    tr = Track(dets[i], self.cfg)
                    tracks.append(tr)
                    assign[i] = tr.id
            assignments.append(assign)
        everything = tracks + dead
        confirmed = [tr.id for tr in everything if tr.n_hits >= self.confirm_hits]
        conf = set(confirmed)
        assignments = [[a if a in conf else 0 for a in row] for row in assignments]
        return SortResult(assignments, confirmed, list(observations),
                          observations[0].n_channels if observations else 0)


class TrackerOnlySorter(_TrackingSorter):
    """Kalman tracks + Mahalanobis gating on bearing and power (no fingerprint, no GNN)."""

    label = "tracker-only"

    def __init__(self, cfg=None, *, gate: float = 9.21, use_fingerprint: bool = False,
                 **kw):
        super().__init__(cfg, **kw)
        self.gate = float(gate)
        self.use_fp = bool(use_fingerprint)
        if use_fingerprint:
            self.label = "tracker+fingerprint"

    def _scores(self, dets, tracks, slot):
        S = np.full((len(dets), len(tracks) + 1), -np.inf)
        S[:, 0] = -self.gate                  # a new track costs the gate
        for j, tr in enumerate(tracks):
            for i, d in enumerate(dets):
                e = tr.edge_features(d, slot)
                m2 = e[0] ** 2 + e[1] ** 2 + (e[2] ** 2 + e[3] ** 2 if self.use_fp else 0.0)
                if m2 <= self.gate:
                    S[i, j + 1] = -m2
        return S


class GATSorter(_TrackingSorter):
    """The learned graph-attention association over Kalman tracks."""

    label = "GAT sorter"

    def __init__(self, cfg=None, *, hidden: int = 32, seed: int = 0, **kw):
        super().__init__(cfg, **kw)
        self.net = _GATNet(np.random.default_rng(seed), hidden=hidden)
        self.info: dict = {}

    def _scores(self, dets, tracks, slot):
        D, T = len(dets), len(tracks)
        e = np.zeros((D, max(T, 1), N_EDGE))
        for j, tr in enumerate(tracks):
            for i, d in enumerate(dets):
                e[i, j] = tr.edge_features(d, slot)
        E, md, mt = _pad_graph([e[:, :T] if T else e[:, :0]], D, max(T, 1))
        with nn.no_grad():
            logits = self.net(E, md, mt).data[0].astype(np.float64)        # (D, T+1)
        if T == 0:
            logits = logits[:, :1]
        return logits[:, :T + 1]

    # ---------------------------------------------------------------- training
    def training_graphs(self, scene: Scene) -> list[tuple[np.ndarray, np.ndarray]]:
        """Teacher-forced graphs: tracks follow the true associations; clutter spawns
        tentative tracks that are never updated (realistic negative candidates)."""
        tracks: dict = {}                     # emitter_id -> Track
        clutter: list[Track] = []
        out = []
        for o in scene.observations:
            t = o.slot
            clutter = [c for c in clutter if t - c.first_slot <= self.tentative_window]
            for k in [k for k, tr in tracks.items() if t - tr.last_slot > self.max_gap]:
                del tracks[k]
            cand = list(tracks.items()) + [(None, c) for c in clutter]
            if o.detections:
                D, T = len(o.detections), len(cand)
                e = np.zeros((D, T, N_EDGE))
                y = np.zeros(D, dtype=np.int64)
                for i, d in enumerate(o.detections):
                    for j, (_, tr) in enumerate(cand):
                        e[i, j] = tr.edge_features(d, t)
                    eid = d.emitter_id
                    for j, (k, _) in enumerate(cand):
                        if k is not None and k == eid:
                            y[i] = j + 1
                out.append((e, y))
            for d in o.detections:
                if d.emitter_id is None:
                    clutter.append(Track(d, self.cfg))
                elif d.emitter_id in tracks:
                    tracks[d.emitter_id].update(d)
                else:
                    tracks[d.emitter_id] = Track(d, self.cfg)
        return out

    def fit(self, scenes: Sequence[Scene], *, steps: int = 1500, batch: int = 64,
            lr: float = 3e-3, seed: int = 0) -> dict:
        import time
        graphs = [g for sc in scenes for g in self.training_graphs(sc)]
        rng = np.random.default_rng(seed)
        opt = nn.Adam(self.net.parameters(), lr=lr)
        hist = []
        t0 = time.perf_counter()
        for _ in range(steps):
            idx = rng.integers(0, len(graphs), size=batch)
            sel = [graphs[i] for i in idx]
            Dm = max(g[0].shape[0] for g in sel)
            Tm = max(max(g[0].shape[1] for g in sel), 1)
            E, md, mt = _pad_graph([g[0] for g in sel], Dm, Tm)
            Y = np.zeros((batch, Dm), dtype=np.int64)
            for b, g in enumerate(sel):
                Y[b, :len(g[1])] = g[1]
            opt.zero_grad()
            logits = self.net(E, md, mt)
            loss = nn.cross_entropy(logits, Y, weights=md.astype(np.float64))
            loss.backward()
            opt.step()
            hist.append(float(loss.data))
        self.info = {"n_graphs": len(graphs), "steps": steps,
                     "train_seconds": time.perf_counter() - t0,
                     "final_loss": float(np.mean(hist[-50:])),
                     "n_params": self.net.n_parameters()}
        return self.info


class ClusteringSorter:
    """Static hierarchical clustering of detection features over the whole window.

    The classical de-interleaving baseline: standardise (bearing, power, cfo, rise),
    single-pass Ward clustering, cut at ``threshold``. It has no motion model, so it
    is right for static emitters and wrong once bearings drift or cross.
    """

    label = "clustering"

    def __init__(self, cfg: SceneConfig | None = None, *, threshold: float = 20.0,
                 min_size: int = 5):
        self.cfg = cfg or SceneConfig()
        self.threshold = float(threshold)
        self.min_size = int(min_size)

    def sort(self, observations: Sequence[Observation]) -> SortResult:
        from scipy.cluster.hierarchy import fcluster, linkage

        feats, where = [], []
        for t, o in enumerate(observations):
            for i, d in enumerate(o.detections):
                feats.append([d.bearing / self.cfg.bearing_sigma / 4.0,
                              d.power / self.cfg.power_sigma / 4.0,
                              d.cfo / self.cfg.cfo_sigma, d.rise / self.cfg.rise_sigma])
                where.append((t, i))
        assignments = [[0] * len(o.detections) for o in observations]
        if len(feats) < 2:
            return SortResult(assignments, [], list(observations),
                              observations[0].n_channels if observations else 0)
        lab = fcluster(linkage(np.asarray(feats), method="ward"), self.threshold,
                       criterion="distance")
        sizes = np.bincount(lab)
        confirmed = sorted({int(l) for l in lab if sizes[l] >= self.min_size})
        conf = set(confirmed)
        for (t, i), l in zip(where, lab):
            assignments[t][i] = int(l) if int(l) in conf else 0
        return SortResult(assignments, confirmed, list(observations),
                          observations[0].n_channels)


def dbscan(X: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """Plain DBSCAN (Ester et al. 1996) in numpy: labels ``0..k-1``, ``-1`` for noise.

    A point with at least ``min_samples`` neighbours within ``eps`` (itself
    included) is a core point; clusters are the connected components of core
    points plus the border points they reach. ``O(N^2)`` memory, which is fine for
    the few hundred detections of one sorting window.
    """
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    labels = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return labels
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    nbrs = [np.flatnonzero(row <= eps * eps) for row in d2]
    core = np.array([len(nb) >= min_samples for nb in nbrs])
    k = 0
    for i in range(n):
        if labels[i] != -1 or not core[i]:
            continue
        labels[i] = k
        stack = [i]
        while stack:
            j = stack.pop()
            if not core[j]:
                continue
            for q in nbrs[j]:
                if labels[q] == -1:
                    labels[q] = k
                    stack.append(int(q))
        k += 1
    return labels


class DBSCANSorter:
    """Density-based clustering of detection features over the whole window.

    The other classical static de-interleaver (density rather than Ward variance):
    the same standardised (bearing, power, cfo, rise) features as
    :class:`ClusteringSorter`, clustered with DBSCAN; noise points go to the clutter
    track. No motion model, so like Ward clustering it suits static emitters and
    smears a drifting or crossing one into several clusters. ``eps = 2.2`` was
    picked on scenes from seeds disjoint from exp34's evaluation seeds.
    """

    label = "DBSCAN"

    def __init__(self, cfg: SceneConfig | None = None, *, eps: float = 2.2,
                 min_samples: int = 5, min_size: int = 5):
        self.cfg = cfg or SceneConfig()
        self.eps = float(eps)
        self.min_samples = int(min_samples)
        self.min_size = int(min_size)

    def sort(self, observations: Sequence[Observation]) -> SortResult:
        feats, where = [], []
        for t, o in enumerate(observations):
            for i, d in enumerate(o.detections):
                feats.append([d.bearing / self.cfg.bearing_sigma / 4.0,
                              d.power / self.cfg.power_sigma / 4.0,
                              d.cfo / self.cfg.cfo_sigma, d.rise / self.cfg.rise_sigma])
                where.append((t, i))
        assignments = [[0] * len(o.detections) for o in observations]
        if len(feats) < 2:
            return SortResult(assignments, [], list(observations),
                              observations[0].n_channels if observations else 0)
        lab = dbscan(np.asarray(feats), self.eps, self.min_samples) + 1   # 0 = clutter
        sizes = np.bincount(lab)
        confirmed = sorted({int(l) for l in lab if l > 0 and sizes[l] >= self.min_size})
        conf = set(confirmed)
        for (t, i), l in zip(where, lab):
            assignments[t][i] = int(l) if int(l) in conf else 0
        return SortResult(assignments, confirmed, list(observations),
                          observations[0].n_channels)


class _MHTTrack:
    """A lightweight, cloneable Kalman track for the MHT (copy-on-write per hypothesis)."""

    __slots__ = ("kb", "kp", "fp", "fp_n", "last_slot", "n_hits", "cfg")

    def __init__(self, det: FingerprintedDetection, cfg: SceneConfig):
        self.cfg = cfg
        self.kb = _CVKalman(det.bearing, cfg.bearing_sigma ** 2, q=0.01)
        self.kp = _CVKalman(det.power, cfg.power_sigma ** 2, q=0.01)
        self.fp = np.array([det.cfo, det.rise], dtype=np.float64)
        self.fp_n = 1
        self.last_slot = det.slot
        self.n_hits = 1

    def clone(self) -> "_MHTTrack":
        c = object.__new__(_MHTTrack)
        c.cfg = self.cfg
        c.kb = _CVKalman.__new__(_CVKalman)
        c.kb.x, c.kb.P, c.kb.r, c.kb.q = self.kb.x.copy(), self.kb.P.copy(), self.kb.r, self.kb.q
        c.kp = _CVKalman.__new__(_CVKalman)
        c.kp.x, c.kp.P, c.kp.r, c.kp.q = self.kp.x.copy(), self.kp.P.copy(), self.kp.r, self.kp.q
        c.fp, c.fp_n = self.fp.copy(), self.fp_n
        c.last_slot, c.n_hits = self.last_slot, self.n_hits
        return c

    def log_lik(self, det: FingerprintedDetection, slot: int) -> tuple[float, float]:
        """(Gaussian log-likelihood of ``det`` under this track, Mahalanobis d^2)."""
        k = max(1, slot - self.last_slot)
        db, sb = self.kb.innovation(det.bearing, k)
        dp, sp = self.kp.innovation(det.power, k)
        sig2 = np.array([self.cfg.cfo_sigma, self.cfg.rise_sigma]) ** 2 * (1.0 + 1.0 / self.fp_n)
        df = np.array([det.cfo, det.rise]) - self.fp
        d2 = db * db / sb + dp * dp / sp + float((df * df / sig2).sum())
        logdet = np.log(sb) + np.log(sp) + float(np.log(sig2).sum())
        return -0.5 * (d2 + logdet + 4.0 * np.log(2.0 * np.pi)), d2

    def update(self, det: FingerprintedDetection) -> None:
        k = max(1, det.slot - self.last_slot)
        self.kb.update(det.bearing, k)
        self.kp.update(det.power, k)
        self.fp_n += 1
        self.fp += (np.array([det.cfo, det.rise]) - self.fp) / self.fp_n
        self.last_slot = det.slot
        self.n_hits += 1


@dataclass
class _Hyp:
    score: float
    tracks: dict                    # track key -> _MHTTrack (shared until updated)
    history: list                   # per slot: tuple of track keys (0 = clutter)


class MHTSorter:
    """Classical track-oriented multiple-hypothesis tracker (Reid / Blackman), no ML.

    The non-learned counterpart of :class:`GATSorter` over the same Kalman tracks.
    It keeps a beam of up to ``beam`` *global* association hypotheses; each slot every
    hypothesis is expanded over all one-to-one assignments of the slot's detections to
    {an existing track, a new track, clutter}, scored by the standard log-likelihood
    ratio against the all-clutter explanation:

    * detection ``d`` on track ``j``: ``log P_D + log g_j(d) - log(lambda_FA f_FA)``, with
      ``g_j`` the Gaussian likelihood of the Kalman bearing / power innovations and the
      fingerprint residual (only pairs inside the chi-square ``gate`` are considered);
    * a track with no detection this slot: ``log(1 - P_D)``;
    * a new track: ``log(lambda_birth / lambda_FA)``; clutter: ``0``.

    The best ``beam`` hypotheses survive; **N-scan pruning** then discards every
    hypothesis whose decision ``n_scan`` slots ago disagrees with the current best's,
    so an ambiguity (a crossing, a decoy flicker) is resolved with ``n_scan`` slots of
    hindsight rather than greedily. Track keys are ``(birth slot, detection index)`` so
    the same decision means the same key in every hypothesis. Tracks unseen for
    ``max_gap`` slots are retired; the output is the best hypothesis's association,
    with tracks of at least ``confirm_hits`` detections confirmed.
    """

    label = "MHT (classical)"

    def __init__(self, cfg: SceneConfig | None = None, *, beam: int = 12, n_scan: int = 3,
                 gate: float = 18.47, p_d: float | None = None,
                 lambda_birth: float = 0.02, max_children: int = 8, max_gap: int = 8,
                 confirm_hits: int = 3, max_opts: int = 5):
        self.cfg = cfg or SceneConfig()
        self.beam, self.n_scan, self.gate = int(beam), int(n_scan), float(gate)
        self.p_d = float(self.cfg.p_d if p_d is None else p_d)
        self.lambda_birth = float(lambda_birth)
        self.max_children = int(max_children)
        self.max_gap, self.confirm_hits = int(max_gap), int(confirm_hits)
        self.max_opts = int(max_opts)       # options kept per detection (best first)

    def _clutter_logdensity_rate(self, n_channels: int) -> float:
        """``log(lambda_FA f_FA)``: false-alarm rate times the uniform feature density."""
        c = self.cfg
        vol = ((c.sector[1] - c.sector[0]) * (c.noise_power[1] - c.noise_power[0] + 30.0)
               * (c.cfo_range[1] - c.cfo_range[0]) * (c.rise_range[1] - c.rise_range[0]))
        lam = max(c.p_fa * n_channels, 1e-3)
        return float(np.log(lam) - np.log(vol))

    def _expand(self, h: _Hyp, dets, slot, log_clutter, log_new):
        keys = list(h.tracks)
        # per detection: candidate (key, score, track) options inside the gate
        opts = []
        for i, d in enumerate(dets):
            row = [(0, 0.0), (("new", slot, i), log_new)]
            for k in keys:
                ll, d2 = h.tracks[k].log_lik(d, slot)
                if d2 <= self.gate:
                    row.append((k, np.log(self.p_d) + ll - log_clutter))
            row.sort(key=lambda x: -x[1])
            opts.append(row[:self.max_opts])
        miss = np.log(max(1.0 - self.p_d, 1e-6))
        children: list[tuple[float, tuple]] = []

        def dfs(i, used, acc, choice):
            if i == len(dets):
                n_hit = sum(1 for c in choice if c != 0 and c[0] != "new")
                s = acc + miss * (len(keys) - n_hit)
                children.append((s, tuple(choice)))
                return
            for k, sc in opts[i]:
                if k != 0 and k[0] != "new" and k in used:
                    continue
                dfs(i + 1, used | ({k} if (k != 0 and k[0] != "new") else set()),
                    acc + sc, choice + [k])
        dfs(0, frozenset(), 0.0, [])
        children.sort(key=lambda x: -x[0])
        out = []
        for s, choice in children[:self.max_children]:
            tracks = dict(h.tracks)
            row = []
            for d, k in zip(dets, choice):
                if k == 0:
                    row.append(0)
                elif k[0] == "new":
                    key = (slot, k[2])
                    tracks[key] = _MHTTrack(d, self.cfg)
                    row.append(key)
                else:
                    tr = tracks[k].clone()
                    tr.update(d)
                    tracks[k] = tr
                    row.append(k)
            out.append(_Hyp(h.score + s, tracks, h.history + [tuple(row)]))
        return out

    def sort(self, observations: Sequence[Observation]) -> SortResult:
        if not observations:
            return SortResult([], [], [], 0)
        M = observations[0].n_channels
        log_clutter = self._clutter_logdensity_rate(M)
        log_new = float(np.log(self.lambda_birth) - np.log(max(self.cfg.p_fa * M, 1e-3)))
        hyps = [_Hyp(0.0, {}, [])]
        for o in observations:
            t = o.slot
            dets = list(o.detections)
            nxt = []
            for h in hyps:
                # retire tracks that have been silent too long (no further miss charges)
                live = {k: tr for k, tr in h.tracks.items() if t - tr.last_slot <= self.max_gap}
                h = _Hyp(h.score, live, h.history)
                nxt.extend(self._expand(h, dets, t, log_clutter, log_new) if dets else
                           [_Hyp(h.score + np.log(max(1 - self.p_d, 1e-6)) * len(live),
                                 live, h.history + [()])])
            nxt.sort(key=lambda h: -h.score)
            # de-duplicate identical association histories
            seen, uniq = set(), []
            for h in nxt:
                sig = tuple(h.history[-(self.n_scan + 1):])
                key = (sig, tuple(sorted(h.tracks)))
                if key in seen:
                    continue
                seen.add(key)
                uniq.append(h)
            hyps = uniq[:self.beam]
            # N-scan pruning: commit the decision made n_scan slots ago
            if len(hyps[0].history) > self.n_scan:
                ref = hyps[0].history[-1 - self.n_scan]
                hyps = [h for h in hyps if h.history[-1 - self.n_scan] == ref]
        best = hyps[0]
        counts: dict = {}
        for row in best.history:
            for k in row:
                if k != 0:
                    counts[k] = counts.get(k, 0) + 1
        ids = {k: i + 1 for i, k in enumerate(sorted(counts))}
        confirmed = sorted(ids[k] for k, n in counts.items() if n >= self.confirm_hits)
        conf = set(confirmed)
        assignments = [[ids[k] if k != 0 and ids[k] in conf else 0 for k in row]
                       for row in best.history]
        return SortResult(assignments, confirmed, list(observations), M)


class NoSorter:
    """The single-stream baseline: every detection in one track (what the bank sees
    today)."""

    label = "no sorting"

    def sort(self, observations: Sequence[Observation]) -> SortResult:
        return SortResult([[1] * len(o.detections) for o in observations], [1],
                          list(observations),
                          observations[0].n_channels if observations else 0)


# ----------------------------------------------------------------- scoring
def association_metrics(scene: Scene, result: SortResult) -> dict:
    """Purity, completeness and identity swaps of a sort against the truth.

    * ``purity`` -- of detections assigned to confirmed tracks, the fraction whose
      track's majority emitter is their own emitter.
    * ``completeness`` -- per real emitter, the largest share of its detections held by
      a single track (averaged over emitters); 1 = never fragmented.
    * ``swaps`` -- per emitter, how often the track holding its consecutive detections
      changes (identity switches + fragmentation), averaged.
    """
    labels = scene.labels()
    pairs = [(eid, tid) for lab, ass in zip(labels, result.assignments)
             for eid, tid in zip(lab, ass) if tid != 0]
    maj = {}
    for tid in {t for _, t in pairs}:
        ids = [e for e, t in pairs if t == tid]
        maj[tid] = max(set(ids), key=ids.count)
    purity = float(np.mean([maj[t] == e for e, t in pairs])) if pairs else 0.0
    comp, swaps = [], []
    for em in scene.emitters:
        seq = [tid for lab, ass in zip(labels, result.assignments)
               for e, tid in zip(lab, ass) if e == em.emitter_id]
        if not seq:
            continue
        held = [t for t in seq if t != 0]
        comp.append(max(held.count(t) for t in set(held)) / len(seq) if held else 0.0)
        swaps.append(sum(1 for a, b in zip(seq[:-1], seq[1:]) if a != b))
    return {"purity": purity, "completeness": float(np.mean(comp)) if comp else 0.0,
            "swaps": float(np.mean(swaps)) if swaps else 0.0,
            "n_tracks": len(result.confirmed)}


def track_of(scene: Scene, result: SortResult, emitter_id: int) -> int | None:
    """The confirmed track holding most of an emitter's detections (scoring only)."""
    held = [tid for lab, ass in zip(scene.labels(), result.assignments)
            for e, tid in zip(lab, ass) if e == emitter_id and tid != 0]
    return max(set(held), key=held.count) if held else None


# ------------------------------------------------------------ training data
def training_scenes(n: int, channels: ChannelSet, cfg: SceneConfig, *, window: int = 80,
                    seed: int = 0) -> list[Scene]:
    """Random scenes: 1-3 moving emitters, 0-2 decoys, clutter, crossing tracks."""
    rng = np.random.default_rng(seed)
    fams = ("lfsr", "markov", "csprng", "lcg", "arithmetic", "logistic")
    out = []
    for _ in range(n):
        ems = []
        k = int(rng.integers(1, 4))
        for e in range(k):
            gen = make_generator(fams[int(rng.integers(0, len(fams)))], channels.size, rng=rng)
            ems.append(random_emitter(e, gen, rng, cfg))
        for d in range(int(rng.integers(0, 3))):
            real = ems[int(rng.integers(0, len(ems)))]
            gap = None if rng.random() < 0.5 else float(rng.uniform(1.0, 8.0))
            ems.append(decoy_of(real, 50 + d, make_generator("lfsr", channels.size, rng=rng),
                                rng, cfg, offset_deg=float(rng.uniform(1.5, 8.0)),
                                p_present=float(rng.uniform(0.5, 1.0)),
                                fingerprint_gap=gap))
        if k >= 2 and rng.random() < 0.5:        # force a crossing between two emitters
            a, b = ems[0], ems[1]
            mid = window * rng.uniform(0.3, 0.7)
            b.bearing0 = a.bearing0 + rng.uniform(15, 30) * rng.choice([-1, 1])
            b.bearing_rate = a.bearing_rate + (a.bearing0 - b.bearing0) / mid
            b.bearing_accel = a.bearing_accel
        out.append(simulate_scene(ems, channels, cfg, window, rng))
    return out


_GAT_CACHE: dict = {}


def pretrained_gat_sorter(cfg: SceneConfig | None = None, *, n_scenes: int = 300,
                          steps: int = 1500, seed: int = 0, n_channels: int = 16) -> GATSorter:
    """A :class:`GATSorter` trained once per process on :func:`training_scenes`."""
    cfg = cfg or SceneConfig()
    key = (tuple(sorted(vars(cfg).items())), n_scenes, steps, seed, n_channels)
    if key not in _GAT_CACHE:
        s = GATSorter(cfg, seed=seed)
        s.fit(training_scenes(n_scenes, ChannelSet.of_size(n_channels), cfg, seed=seed),
              steps=steps, seed=seed)
        _GAT_CACHE[key] = s
    return _GAT_CACHE[key]
