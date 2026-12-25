"""Cross-profile residual propagation and constrained surface optimization."""

from dataclasses import dataclass

import numpy as np

from .evidence import evidence


def points(values):
    """Validate local (section, crossline, sample) triples without rounding them."""
    p = np.asarray(values)
    if p.shape == (0,):
        return np.empty((0, 3), dtype=int)
    if (p.ndim != 2 or p.shape[1] != 3 or p.dtype.kind not in "iuf"
            or not np.isfinite(p).all() or np.any(p != np.rint(p))
            or np.any((p < 0) | (p >= 128))):
        raise ValueError("Expected integer [section, crossline, sample] triples in [0, 127]")
    return p.astype(int)


def anchors(values):
    result = {}
    for s, x, t in points(values):
        if result.setdefault((s, t), x) != x:
            raise ValueError("Two crosslines specified for the same (section, sample)")
    return result


def validate_stroke(stroke):
    line = points(stroke)
    if (len(line) < 2 or np.any(line[:, 0] != line[0, 0])
            or np.any(np.diff(line[:, 2]) != 1)):
        raise ValueError("Use an ordered, contiguous initial stroke on one section")
    return line.tolist()


@dataclass
class Proposal:
    """The graph is sampled before the historical anchors are reimposed."""

    mask: np.ndarray
    raw: np.ndarray
    start: np.ndarray
    clicks: dict
    locked: dict


def propagate(initial, stroke, clicks):
    """Interpolate two click residuals along the segment in scaled (s, t) space."""
    a = np.asarray(initial)
    if (a.shape != (128, 128) or a.dtype.kind not in "iu"
            or np.any((a < 0) | (a > 127))):
        raise ValueError("Expected a 128 x 128 surface of integer crossline indices")
    a = a.astype(int, copy=False)
    old = anchors(validate_stroke(stroke))
    if any(a[key] != x for key, x in old.items()):
        raise ValueError("The initial surface must honor the initial stroke")
    active = anchors(clicks)
    if len(clicks) != 2 or len(active) != 2:
        raise ValueError("Correction requires two clicks on distinct sections")
    left, right = active
    if left[0] == right[0]:
        raise ValueError("Clicks must lie on distinct sections")
    if any(key in old and old[key] != x for key, x in active.items()):
        raise ValueError("A new click contradicts the initial stroke")

    scale = np.array([16, 32])
    p0, p1 = np.array([left, right], dtype=float) / scale
    grid = np.moveaxis(np.indices(a.shape), 0, -1) / scale
    axis = p1 - p0
    alpha = np.clip(np.sum((grid - p0) * axis, axis=-1) / np.dot(axis, axis), 0, 1)
    radius = np.linalg.norm(grid - p0 - alpha[..., None] * axis, axis=-1)
    mask = radius < 1
    delta = (1 - alpha) * (active[left] - a[left]) + alpha * (active[right] - a[right])
    raw = np.clip(np.rint(a + delta * np.maximum(0, 1 - radius) ** 2), 0, 127).astype(int)

    locked = {**old, **active}
    start = np.where(mask, raw, a)
    for key, x in locked.items():
        start[key] = x
    return Proposal(mask, raw, start, active, locked)


def _rho(z):
    return np.sqrt(1.0 + z * z) - 1


def solve(initial, unary, edges, proposal, max_sweeps=60):
    """Minimize the discrete displacement energy by red-black coordinate descent."""
    if max_sweeps < 1:
        raise ValueError("At least one sweep is required")
    a = np.asarray(initial, dtype=int)
    d = proposal.start - a
    ss, tt = np.indices(a.shape)
    free = proposal.mask.copy()
    for key in proposal.locked:
        free[key] = False
    groups = [np.nonzero(free & ((ss + tt) % 2 == parity)) for parity in (0, 1)]
    neighbors = [(-1, 0, 0), (1, 0, 0), (0, -1, 1), (0, 1, 1)]
    lambda_d, lambda_r = 0.018, 0.45

    def energy():
        data = np.sum(unary[ss, tt, a + d] + lambda_d * np.abs(d))
        pair = sum(np.sum(lambda_r * w * _rho(np.diff(d, axis=ax)))
                   for ax, w in enumerate(edges))
        return float(data + pair)

    history = [energy()]
    for _ in range(max_sweeps):
        changes = 0
        for s, t in groups:
            if not len(s):
                continue
            # Enumerate absolute crosslines, but regularize differences of residuals.
            labels = np.arange(128)[None, :] - a[s, t, None]
            score = unary[s, t] + lambda_d * np.abs(labels)
            for ds, dt, ax in neighbors:
                ns, nt = s + ds, t + dt
                ok = (ns >= 0) & (ns < a.shape[0]) & (nt >= 0) & (nt < a.shape[1])
                u, v, i, j = s[ok], t[ok], ns[ok], nt[ok]
                w = edges[ax][np.minimum(u, i), np.minimum(v, j)]
                score[ok] += lambda_r * w[:, None] * _rho(labels[ok] - d[i, j, None])
            target = score.argmin(axis=1)
            current = a[s, t] + d[s, t]
            idx = np.arange(len(s))
            better = score[idx, target] < score[idx, current] - 1e-8
            d[s[better], t[better]] = target[better] - a[s[better], t[better]]
            changes += int(better.sum())
        history.append(energy())
        if not np.isfinite(history[-1]) or history[-1] > history[-2] + 1e-5:
            raise ArithmeticError("Invalid surface energy or non-monotone update")
        if changes == 0:
            break

    full = a + d
    if (np.any(full[~proposal.mask] != a[~proposal.mask])
            or any(full[key] != x for key, x in proposal.locked.items())):
        raise AssertionError("A fixed crossline changed during optimization")
    return full, dict(energy=history, sweeps=len(history) - 1, converged=changes == 0)


def correct(image, features, initial, stroke, clicks, weights):
    """Correct a surface using normalized amplitudes and normalized decoder features."""
    proposal = propagate(initial, stroke, clicks)
    unary, edges = evidence(image, features, proposal.raw, proposal.clicks,
                            proposal.mask, weights)
    full, _ = solve(initial, unary, edges, proposal)
    return {"A": initial, "start": proposal.start, "full": full, "mask": proposal.mask}
