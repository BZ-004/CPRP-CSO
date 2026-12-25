"""Target-conditioned similarity, seismic structural evidence and graph weights."""

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates, uniform_filter1d


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-6)


def sample_features(features, s, x, t):
    """Interpolate at voxel centers and normalize each C-dimensional descriptor."""
    s, x, t = np.broadcast_arrays(s, x, t)
    coords = (np.stack([s, x, t]).astype(float) + 0.5) * 0.25 - 0.5
    samples = [
        map_coordinates(channel, coords.reshape(3, -1), order=1, mode="nearest",
                        prefilter=False).reshape(x.shape)
        for channel in features
    ]
    return unit(np.stack(samples, axis=-1))


def describe(image, features, s, x, t):
    """The three affinity channels are decoder, left waveform and right waveform."""
    s, x, t = np.broadcast_arrays(s, x, t)
    waves = []
    for side in (-1, 1):
        wave = np.stack([
            image[s, np.clip(x + side * dx, 0, 127), np.clip(t + lag, 0, 127)]
            for dx in (2, 5) for lag in range(-3, 4)
        ], axis=-1)
        waves.append(unit(wave - wave.mean(axis=-1, keepdims=True)))
    return (sample_features(features, s, x, t), *waves)


def structure(image, window=9):
    """B measures how much an additional lag improves dip-aligned correlation."""
    v = np.asarray(image, dtype=np.float32)
    if v.shape != (128, 128, 128) or not np.isfinite(v).all():
        raise ValueError("Expected a finite 128-cube")
    s, x, t = np.ogrid[:128, :128, :128]

    def trace(dx, dt):
        return v[s, (x + dx).clip(0, 127), (t + dt).clip(0, 127)]

    def mean(z):
        return uniform_filter1d(z, window, axis=2, mode="nearest")

    def cost(a, b):
        ma, mb = mean(a), mean(b)
        va = np.maximum(mean(a * a) - ma * ma, 0)
        vb = np.maximum(mean(b * b) - mb * mb, 0)
        power = np.sqrt(va * vb)
        corr = np.clip((mean(a * b) - ma * mb) / (power + 1e-5), -1, 1)
        return 1 - corr, power

    def dip(side):
        slopes = np.arange(-2, 3)
        near = trace(side * 2, 0)
        scores = np.stack([cost(near, trace(side * 4, side * h))[0] for h in slopes])
        return slopes[scores.argmin(axis=0)].astype(np.int16)

    dl, dr = dip(-1), dip(1)
    lag = dl + dr
    left = trace(-2, 0)
    continuous, power = cost(left, trace(2, lag))
    best = continuous.copy()
    for shift in (-6, -4, -2, 2, 4, 6):
        best = np.minimum(best, cost(left, trace(2, lag + shift))[0])
    score = (continuous - best) * power / (power + 0.03) * np.exp(-0.25 * np.abs(dl - dr))
    score = gaussian_filter(score, (0.8, 0.6, 1.4))
    score[:, :4] = score[:, -4:] = 0
    score[:, :, :14] = score[:, :, -14:] = 0
    return score


def _edges(image, features, field, proposal, weights):
    """Evaluate direction-aware affinities W on the unpinned proposal."""
    ss, tt = np.indices(proposal.shape)
    desc = describe(image, features, ss, proposal, tt)
    grads = np.gradient(gaussian_filter(field, 1.2))
    tensor = np.empty((*proposal.shape, 3, 3))
    for i in range(3):
        for j in range(i + 1):
            entry = gaussian_filter(grads[i] * grads[j], 2)[ss, proposal, tt]
            tensor[..., i, j] = tensor[..., j, i] = entry

    vals, vecs = np.linalg.eigh(tensor)
    normal = vecs[..., -1]
    confidence = (vals[..., 2] - vals[..., 1]) / (vals[..., 2] + 1e-4)
    edges = []
    # Surface axes (s, t) correspond to components 0 and 2 of the 3D normal.
    for axis in (0, 1):
        lo = (slice(None, -1), slice(None)) if axis == 0 else (slice(None), slice(None, -1))
        hi = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
        similarity = sum(k * np.sum(v[lo] * v[hi], axis=-1)
                         for k, v in zip(weights, desc)) / max(sum(weights), 1e-8)
        dx = proposal[hi] - proposal[lo]
        crossing = np.abs(normal[lo][..., axis * 2] + normal[lo][..., 1] * dx) / np.sqrt(1.0 + dx * dx)
        edges.append(np.clip(np.exp(2 * (similarity - 1) - 2 * confidence[lo] * crossing), 0.05, 1))
    return edges


def evidence(image, features, proposal, active, mask, weights):
    """Construct unary costs over all 128 candidate crosslines and fixed graph edges."""
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (3,) or not np.isfinite(weights).all():
        raise ValueError("Expected three finite affinity coefficients")
    if (features.ndim != 4 or features.shape[1:] != (32, 32, 32)
            or features.shape[0] == 0 or not np.isfinite(features).all()):
        raise ValueError("Expected finite [C,32,32,32] feature maps")
    field = structure(image)
    coords = np.array([(s, x, t) for (s, t), x in active.items()])
    proto = sample_features(features, *coords.T)
    unary = np.zeros((*proposal.shape, 128), dtype=np.float32)
    s, t = np.nonzero(mask)
    xx = np.arange(128)[None, :]
    for offset in range(0, len(s), 32):
        ss, tt = s[offset:offset + 32, None], t[offset:offset + 32, None]
        sam = sample_features(features, ss, xx, tt)
        similarity = np.maximum(np.sum(sam * proto[0], axis=-1), np.sum(sam * proto[1], axis=-1))
        unary[ss[:, 0], tt[:, 0]] = -(0.5 * similarity + 1.5 * field[ss, xx, tt])
    unary = gaussian_filter1d(unary, 1, axis=-1)
    return unary, _edges(image, features, field, proposal, weights)
