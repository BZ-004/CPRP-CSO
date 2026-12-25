"""Geometry, learned crossline scores and initial surface decoding."""

import numpy as np
import torch
from torch import nn

from .surface import anchors

GEO_CHANNELS = 8


def _ordered(points):
    return [[int(s), int(x), int(t)] for (s, t), x in sorted(anchors(points).items())]


def normalize(segments):
    """Fill gaps on training strokes and check crossline consistency."""
    if not 1 <= len(segments) <= 32:
        raise ValueError("Expected 1 to 32 prompt segments")
    expanded = []
    for segment in segments:
        line = _ordered(segment)
        if len(line) < 2 or line[0][0] != line[-1][0]:
            raise ValueError("A stroke needs two or more samples on one section")
        s, x, t = np.asarray(line).T
        rows = np.arange(t[0], t[-1] + 1)
        values = np.rint(np.interp(rows, t, x)).astype(int)
        expanded.append([[int(s[0]), int(xx), int(tt)] for xx, tt in zip(values, rows)])
    return expanded, _ordered([p for line in expanded for p in line])


def _profile(lines):
    """Extrapolate using each terminal tangent fitted to at most five samples."""
    if len(lines) == 1:
        line = lines[0]

        def slope(ps):
            mt = sum(p[2] for p in ps) / len(ps)
            mx = sum(p[1] for p in ps) / len(ps)
            return (sum((p[2] - mt) * (p[1] - mx) for p in ps)
                    / sum((p[2] - mt) ** 2 for p in ps))

        first, last = line[0], line[-1]
        left, right = slope(line[:5]), slope(line[-5:])
        known = {t: x for _, x, t in line}
        # Do not clip this prior. Clipping is applied to the geometry channel only.
        return np.array([
            known[t] if t in known else
            int(round(first[1] + left * (t - first[2]))) if t < first[2] else
            int(round(last[1] + right * (t - last[2]))) for t in range(128)
        ], dtype=np.float32)

    # Some training updates supply two segments on the same section.
    ordered = _ordered([p for line in lines for p in line])
    _, xs, ts = np.asarray(ordered).T
    rows = np.arange(128)
    g = np.interp(rows, ts, xs)
    first = np.array(min(lines, key=lambda line: line[0][2]))[:5]
    last = np.array(max(lines, key=lambda line: line[-1][2]))[-5:]
    for end, mask, i in ((first, rows < ts[0], 0), (last, rows > ts[-1], -1)):
        slope = float(np.polyfit(end[:, 2], end[:, 1], 1)[0])
        g[mask] = xs[i] + slope * (rows[mask] - ts[i])
    g = np.clip(g, 0, 127).astype(np.float32)
    g[ts] = xs
    return g


def geometry_features(segments):
    """Compute the reference surface and six candidate-independent channels."""
    expanded, points = normalize(segments)
    sections = sorted({p[0] for p in points})
    profiles = np.stack([
        _profile(sorted([line for line in expanded if line[0][0] == s],
                        key=lambda line: line[0][2]))
        for s in sections
    ])
    g = np.stack([np.interp(np.arange(128), sections, col) for col in profiles.T],
                 axis=1).astype(np.float32)
    ss, tt = np.indices(g.shape)
    best = np.full(g.shape, np.inf)
    ds, dt = np.zeros_like(g), np.zeros_like(g)
    for s, x, t in points:
        g[s, t] = x
        distance = (ss - s) ** 2 + (tt - t) ** 2
        use = distance < best
        best[use] = distance[use]
        ds[use], dt[use] = ss[use] - s, tt[use] - t
    gs, gt = np.gradient(g)
    row = np.stack((np.clip(g, 0, 127) / 127.0, np.clip(gs, -4, 4) / 4.0,
                    np.clip(gt, -4, 4) / 4.0, np.sqrt(best) / (127 * np.sqrt(2)),
                    ds / 127.0, dt / 127.0), axis=-1).astype(np.float32)
    return g, row, points


class ResidualHead(nn.Module):
    """Learn a residual score relative to the negative geometric distance."""

    def __init__(self, sam_channels, hidden=48):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(GEO_CHANNELS + sam_channels, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
        )
        self.output = nn.Linear(hidden, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, geometry, features, prior):
        inputs = torch.cat((geometry, features), dim=-1)
        return prior + self.output(self.body(inputs)).squeeze(-1)


def _interpolation_weights(coordinates, volume):
    native = ((coordinates.to(device=volume.device, dtype=volume.dtype) + 0.5) / 4 - 0.5).clamp(0, 31)
    centers = torch.arange(32, device=volume.device, dtype=volume.dtype)
    return (1 - (native[..., None] - centers).abs()).clamp_min(0)


def sample_native(volume, rows):
    """Trilinear interpolation without materializing a dense 128-cube per channel."""
    rr = torch.as_tensor(rows, device=volume.device)
    sw = _interpolation_weights(rr[:, 0], volume)
    tw = _interpolation_weights(rr[:, 1], volume)
    xw = _interpolation_weights(torch.arange(128), volume)
    planes = torch.einsum("rs,csxt->rcxt", sw, volume[0])
    lines = (planes * tw[:, None, None, :]).sum(-1)
    return (lines @ xw.T).permute(0, 2, 1).contiguous()


def candidate_inputs(g, row, volume, rows):
    rows = np.asarray(rows, dtype=np.int64)
    s, t = rows.T
    gg = torch.as_tensor(g[s, t], device=volume.device, dtype=torch.float32)
    xs = torch.arange(128, device=volume.device)[None, :]
    delta = (xs - gg[:, None]) / 127.0
    r = torch.as_tensor(row[s, t], device=volume.device)[:, None, :].expand(-1, 128, -1)
    geo = torch.cat((delta[..., None], delta.abs()[..., None], r), -1)
    return geo, sample_native(volume, rows), -(xs - gg[:, None]).abs()


def decode(scores, profile, locks, smooth=0.2):
    """Find a maximum-score path subject to hard stroke anchors on one section."""
    scores = np.asarray(scores, dtype=np.float64).copy()
    width, rows = scores.shape
    for x, t in locks:
        value = scores[x, t]
        scores[:, t] = -np.inf
        scores[x, t] = value
    states = np.arange(width)
    running = scores[:, 0].copy()
    back = np.zeros((rows, width), dtype=np.int32)
    for t in range(1, rows):
        slope = np.clip(profile[t] - profile[t - 1], -2.0, 2.0)
        transitions = running[:, None] - smooth * np.abs(states[None, :] - states[:, None] - slope)
        back[t] = transitions.argmax(axis=0)
        running = scores[:, t] + transitions[back[t], states]
    path = np.empty(rows, dtype=np.int16)
    state = int(running.argmax())
    for t in range(rows - 1, -1, -1):
        path[t] = state
        if t:
            state = int(back[t, state])
    return path


@torch.no_grad()
def predict(head, volume, segments, chunk=64):
    g, row, points = geometry_features(segments)
    rows = np.indices(g.shape).reshape(2, -1).T
    scores = np.empty((128, 128, 128), dtype=np.float32)
    for offset in range(0, len(rows), chunk):
        block = rows[offset:offset + chunk]
        values = head(*candidate_inputs(g, row, volume, block)).cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite crossline scores")
        scores[block[:, 0], :, block[:, 1]] = values
    surface = np.empty(g.shape, dtype=int)
    for s in range(len(g)):
        locks = [(x, t) for ss, x, t in points if ss == s]
        surface[s] = decode(scores[s], g[s], locks)
    if any(surface[s, t] != x for s, x, t in points):
        raise AssertionError("Initial surface missed a prompt")
    return surface
