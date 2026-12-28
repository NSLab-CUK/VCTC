"""Exact conditional temporal-closure statistics for directed event streams.

The null model independently permutes source and target labels at each mediator.
Its variance is a reference variance, not a variance of future edge labels.
Only NumPy is required by this module. Times must share one physical time unit.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import comb, exp, fsum, isfinite, sqrt
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class KernelStats:
    m: int
    n: int
    S: float
    R2: float
    C2: float
    F: float


def _validate_scales(T: float, tau_r: float, tau_g: float, delta: float) -> None:
    if not isfinite(T):
        raise ValueError("T must be finite")
    if any(not isfinite(v) or v <= 0 for v in (tau_r, tau_g, delta)):
        raise ValueError("tau_r, tau_g and delta must be finite and positive")


def _times(values: Iterable[float], T: float) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.isfinite(arr).all() or np.any(arr >= T):
        raise ValueError("All event times must be finite and strictly before T")
    return arr if len(arr) < 2 or np.all(arr[1:] >= arr[:-1]) else np.sort(arr, kind="stable")


def kernel_matrix(s, t, T, tau_r, tau_g, delta) -> np.ndarray:
    """Brute-force kernel in the supplied event order (small checks only)."""
    _validate_scales(T, tau_r, tau_g, delta)
    s = np.asarray(s, dtype=float).reshape(-1)
    t = np.asarray(t, dtype=float).reshape(-1)
    if not np.isfinite(s).all() or not np.isfinite(t).all():
        raise ValueError("Event times must be finite")
    if np.any(s >= T) or np.any(t >= T):
        raise ValueError("Event times must be strictly before T")
    gap = t[None, :] - s[:, None]
    legal = (gap > 0) & (gap <= delta)
    # Mask before exponentiation: invalid negative gaps must never overflow.
    out = np.zeros(gap.shape, dtype=float)
    rows, cols = np.nonzero(legal)
    out[rows, cols] = np.exp(-(T - t[cols]) / tau_r - gap[rows, cols] / tau_g)
    return out


def _decayed_window_sums(times, weights, queries, rate, delta):
    """Sorted two-pointer scan of weighted exp(-rate*(query-time)).

    The valid interval is query-delta <= time < query. Every event enters
    and leaves once. Exponents use local differences and are nonpositive.
    """
    result = np.zeros(len(queries), dtype=float)
    left = added = 0
    total = 0.0
    previous = None
    for j, query in enumerate(queries):
        if previous is not None:
            total *= exp(-rate * (query - previous))
        while left < added and query - times[left] > delta:
            total -= weights[left] * exp(-rate * (query - times[left]))
            left += 1
        if left == added:
            total = 0.0
        while added < len(times) and times[added] < query:
            if query - times[added] <= delta:
                total += weights[added] * exp(-rate * (query - times[added]))
            else:
                left = added + 1
            added += 1
        # Any negative amount here is accumulated roundoff in a nonnegative sum.
        if total < -1e-10 * max(1.0, added - left):
            raise FloatingPointError("Negative temporal scan sum")
        total = max(0.0, total)
        result[j] = total
        previous = query
    return result


def kernel_statistics(s, t, T, tau_r, tau_g, delta, method="scan") -> KernelStats:
    """Compute S, row/column sum squares and kernel square sum.

    The scan costs O(m+n) after sorting and stores O(m+n) scalar arrays;
    it never materializes an m by n kernel. 'brute' is for verification.
    """
    _validate_scales(T, tau_r, tau_g, delta)
    s, t = _times(s, T), _times(t, T)
    m, n = len(s), len(t)
    if method not in {"scan", "brute"}:
        raise ValueError("method must be 'scan' or 'brute'")
    if m == 0 or n == 0:
        return KernelStats(m, n, 0.0, 0.0, 0.0, 0.0)
    if method == "brute":
        K = kernel_matrix(s, t, T, tau_r, tau_g, delta)
        rows, cols = K.sum(axis=1), K.sum(axis=0)
        return KernelStats(m, n, float(K.sum()), float(rows @ rows),
                           float(cols @ cols), float(np.sum(K * K)))
    recency = np.exp(-(T - t) / tau_r)
    cols = recency * _decayed_window_sums(s, np.ones(m), t, 1 / tau_g, delta)
    # Reverse time changes the outgoing future interval into a past interval.
    rows = _decayed_window_sums(-t[::-1], recency[::-1], -s[::-1],
                                1 / tau_g, delta)
    squared_cols = recency**2 * _decayed_window_sums(s, np.ones(m), t, 2 / tau_g, delta)
    return KernelStats(m, n, float(fsum(cols)), float(rows @ rows),
                       float(cols @ cols), float(fsum(squared_cols)))


def _nonnegative(value: float, scale: float, name: str) -> float:
    # Scale-relative even for small kernels; an absolute unit floor would
    # silently accept an error much larger than an almost-zero kernel itself.
    tolerance = 1e-10 * max(np.finfo(float).tiny, scale)
    if not isfinite(value) or value < -tolerance:
        raise FloatingPointError(f"{name} is negative beyond floating-point tolerance: {value}")
    return max(0.0, value)


def conditional_moments(stats: KernelStats, a: int, b: int) -> tuple[float, float]:
    """Mean and exact variance under independent fixed-size label subsets."""
    m, n, S, R2, C2, F = (stats.m, stats.n, stats.S, stats.R2, stats.C2, stats.F)
    if int(a) != a or int(b) != b or not (0 <= a <= m and 0 <= b <= n):
        raise ValueError("a and b must be valid integer subset sizes")
    if m == 0 or n == 0 or a == 0 or b == 0:
        return 0.0, 0.0
    p, q = a / m, b / n
    mu = p * q * S
    alpha = p * (1 - p) * m / (m - 1) if m > 1 else 0.0
    beta = q * (1 - q) * n / (n - 1) if n > 1 else 0.0
    Jr = _nonnegative(R2 - S * S / m, max(R2, S * S / m), "Jr")
    Jc = _nonnegative(C2 - S * S / n, max(C2, S * S / n), "Jc")
    JK = _nonnegative(F - R2 / n - C2 / m + S * S / (m * n),
                      F + R2 / n + C2 / m + S * S / (m * n), "JK")
    variance = alpha * q * q * Jr + beta * p * p * Jc + alpha * beta * JK
    return float(mu), float(variance)


def moments_from_matrix(K, a, b):
    """Reference convenience routine for any finite real kernel matrix."""
    K = np.asarray(K, dtype=float)
    if K.ndim != 2 or not np.isfinite(K).all():
        raise ValueError("K must be a finite matrix")
    rows, cols = K.sum(axis=1), K.sum(axis=0)
    stats = KernelStats(*K.shape, float(K.sum()), float(rows @ rows),
                        float(cols @ cols), float(np.sum(K * K)))
    return conditional_moments(stats, a, b)


def enumerated_moments(K, a, b, max_configurations=1_000_000):
    """Enumerate the entire finite reference distribution on a small kernel."""
    K = np.asarray(K, dtype=float)
    moments_from_matrix(K, a, b)  # validate dimensions and subset sizes
    m, n = K.shape
    if comb(m, a) * comb(n, b) > max_configurations:
        raise ValueError("Enumeration exceeds max_configurations")
    values = [float(K[np.ix_(ix, iy)].sum())
              for ix in combinations(range(m), a)
              for iy in combinations(range(n), b)]
    return float(np.mean(values)), float(np.var(values)), np.asarray(values)


def _observed_scan(incoming, outgoing, T, tau_r, tau_g, delta):
    """Accumulate observed closures with active source-label dictionaries."""
    sources = incoming[:, 0].astype(np.int64)
    s = incoming[:, 2]
    total = defaultdict(float)
    counts = Counter()
    values = {}
    left = added = 0
    previous = None
    for _, target, t in outgoing:
        if previous is not None:
            factor = exp(-(t - previous) / tau_g)
            for u in values:
                values[u] *= factor
        while left < added and t - s[left] > delta:
            u = int(sources[left])
            values[u] -= exp(-(t - s[left]) / tau_g)
            counts[u] -= 1
            if counts[u] == 0:
                del counts[u]
                del values[u]
            left += 1
        while added < len(s) and s[added] < t:
            if t - s[added] <= delta:
                u = int(sources[added])
                values[u] = values.get(u, 0.0) + exp(-(t - s[added]) / tau_g)
                counts[u] += 1
            else:
                left = added + 1
            added += 1
        recency = exp(-(T - t) / tau_r)
        for u, value in values.items():
            if u != int(target):
                total[(u, int(target))] += recency * max(0.0, value)
        previous = t
    return total


def compute_features(events, T, W, tau_r, tau_g, delta,
                     kappa=5.0, eps=1e-6, method="scan"):
    """Compute candidate-pair VCTC features using only [T-W,T).

    events: rows (integer source, integer target, timestamp). Repeated events
    are retained; self loops are excluded. Returns all non-diagonal pairs
    supported by a structural directed two-hop wedge, including zero kernels.

    CN counts distinct mediators. RA uses 1/(distinct in-degree + out-degree)
    for each mediator. Q counts the unweighted event-pair opportunities.
    Cycle statistics for u->v are obtained by reading the entry for (v,u).
    """
    _validate_scales(T, tau_r, tau_g, delta)
    if not isfinite(W) or W <= 0 or not isfinite(kappa) or kappa < 0 or eps <= 0 or not isfinite(eps):
        raise ValueError("W and eps must be positive, kappa nonnegative")
    if method not in {"scan", "brute"}:
        raise ValueError("method must be 'scan' or 'brute'")
    events = np.asarray(events, dtype=float)
    if events.size == 0:
        return {}
    if events.ndim != 2 or events.shape[1] != 3 or not np.isfinite(events).all():
        raise ValueError("events must be a finite N by 3 array")
    if not np.equal(events[:, :2], np.floor(events[:, :2])).all():
        raise ValueError("Node identifiers must be integers")
    history = events[(events[:, 2] >= T - W) & (events[:, 2] < T)
                     & (events[:, 0] != events[:, 1])]
    if len(history) > 1 and np.any(history[1:, 2] < history[:-1, 2]):
        history = history[np.argsort(history[:, 2], kind="stable")]
    incoming_by_node, outgoing_by_node = defaultdict(list), defaultdict(list)
    for event in history:
        outgoing_by_node[int(event[0])].append(event)
        incoming_by_node[int(event[1])].append(event)
    features = {}
    for w in sorted(incoming_by_node.keys() & outgoing_by_node.keys()):
        incoming = np.asarray(incoming_by_node[w])
        outgoing = np.asarray(outgoing_by_node[w])
        a_counts = Counter(incoming[:, 0].astype(np.int64))
        b_counts = Counter(outgoing[:, 1].astype(np.int64))
        stats = kernel_statistics(incoming[:, 2], outgoing[:, 2], T,
                                  tau_r, tau_g, delta, method)
        if method == "scan":
            observed = _observed_scan(incoming, outgoing, T, tau_r, tau_g, delta)
        else:
            K = kernel_matrix(incoming[:, 2], outgoing[:, 2], T, tau_r, tau_g, delta)
            observed = {}
            for u in a_counts:
                for v in b_counts:
                    if u != v:
                        observed[(int(u), int(v))] = float(
                            K[np.ix_(incoming[:, 0] == u, outgoing[:, 1] == v)].sum())
        ra = 1.0 / (len(a_counts) + len(b_counts))
        for u, a in a_counts.items():
            for v, b in b_counts.items():
                if u == v:
                    continue
                key = (int(u), int(v))
                row = features.setdefault(key, dict(C=0.0, mu=0.0, V=0.0,
                                                    Q=0.0, CN=0.0, RA=0.0))
                mu, variance = conditional_moments(stats, a, b)
                row["C"] += observed.get(key, 0.0)
                row["mu"] += mu
                row["V"] += variance
                row["Q"] += a * b
                row["CN"] += 1
                row["RA"] += ra
    for row in features.values():
        row["D"] = row["C"] - row["mu"]
        # Complete label degeneracy implies C=mu exactly in real arithmetic.
        if row["V"] == 0.0 and abs(row["D"]) <= 1e-12 * max(1.0, row["C"], row["mu"]):
            row["D"] = 0.0
        row["Z"] = row["Q"] / (row["Q"] + kappa) * row["D"] / sqrt(row["V"] + eps)
    return features
