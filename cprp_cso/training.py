"""Final scoring-head fine-tuning and graph coefficient estimation.

Only the residual scoring head is optimized by AdamW. Frozen feature extraction
and graph calibration follow separate paths.
"""

from collections import defaultdict
from copy import deepcopy
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch

from .evidence import describe, unit
from .head import candidate_inputs, geometry_features
from .model import normalize_cube
from .surface import points


def loss(scores, target, geometry_correct, keep_weight=0.2):
    """Crossline negative log-likelihood plus mass preservation within two traces."""
    lognorm = torch.logsumexp(scores, 1)
    ce = (lognorm - scores.gather(1, target[:, None]).squeeze(1)).mean()
    keep = scores.sum() * 0
    if geometry_correct.any():
        good, y = scores[geometry_correct], target[geometry_correct]
        allowed = (torch.arange(128, device=scores.device)[None, :] - y[:, None]).abs() <= 2
        keep = (torch.logsumexp(good, 1)
                - torch.logsumexp(good.masked_fill(~allowed, -torch.inf), 1)).mean()
    return ce + keep_weight * keep


def fit_head(model, start_state, batches, load_case, lr=1e-4, keep_weight=0.2):
    """Replay batches against a frozen feature extractor and return a new head.

    load_case(query_id) returns (raw_cube, prompt_segments, correction_segment).
    Each batch provides query_id, phase, mirrored and augmented_points. The latter
    already use the augmented coordinate frame.
    """
    head = deepcopy(model.head)
    head.load_state_dict(start_state, strict=True)
    head.requires_grad_(True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4, foreach=False)

    @lru_cache(maxsize=4)
    def inputs(key, phase, mirrored):
        cube, segments, correction = load_case(key)
        image = normalize_cube(cube)
        if phase and correction is not None and len(correction):
            segments = [*segments, correction]
        if mirrored:
            image = np.ascontiguousarray(image[:, ::-1, :])
            segments = [[[s, 127 - x, t] for s, x, t in line] for line in segments]
        g, row, _ = geometry_features(segments)
        return g, row, model.features(image, segments)

    try:
        for batch in batches:
            g, row, features = inputs(batch["query_id"], batch["phase"], batch["mirrored"])
            samples = points(batch["augmented_points"])
            if not len(samples):
                raise ValueError("A training batch needs labeled rows")
            s, x, t = samples.T
            scores = head(*candidate_inputs(g, row, features, samples[:, [0, 2]]))
            correct = np.abs(np.clip(np.rint(g[s, t]), 0, 127) - x) <= 2
            value = loss(scores, torch.as_tensor(x, device=model.device, dtype=torch.long),
                         torch.as_tensor(correct, device=model.device), keep_weight)
            optimizer.zero_grad(set_to_none=True)
            value.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
    finally:
        inputs.cache_clear()
    return head.eval().requires_grad_(False)


def _similarity(u, v):
    return np.stack([np.sum(a * b, axis=-1) for a, b in zip(u, v)], axis=-1)


def train_pairs(image, features, annotations, prompts, rng):
    """Compare matching three-sample segments with laterally shifted negatives."""
    sticks = defaultdict(dict)
    for s, x, t in np.concatenate([points(annotations), points(prompts)]):
        stick = sticks[int(s)]
        if stick.setdefault(int(t), int(x)) != x:
            stick[int(t)] = -1
    blocks = []
    for s in sorted(sticks):
        others = sorted((j for j in sticks if j != s), key=lambda j: abs(j - s))
        for j in others[:2]:
            common = sticks[s].keys() & sticks[j].keys()
            valid = {t for t in common if min(sticks[s][t], sticks[j][t]) >= 0}
            centers = sorted(t for t in valid if t - 1 in valid and t + 1 in valid)
            if not centers:
                continue
            t = np.asarray(centers)[::3, None] + np.arange(-1, 2)
            x, y = np.vectorize(sticks[s].get)(t), np.vectorize(sticks[j].get)(t)

            def pooled(k, xx):
                return tuple(unit(v.mean(axis=1)) for v in describe(image, features, k, xx, t))

            u = pooled(s, x)
            positive = _similarity(u, pooled(j, y))
            for shift in (-24, -8, -4, 4, 8, 24):
                ok = ((y + shift >= 0) & (y + shift < 128)).all(1)
                if ok.any():
                    other = pooled(j, np.clip(y + shift, 0, 127))
                    blocks.extend((positive - _similarity(u, other))[ok])
    if len(blocks) > 1024:
        return np.asarray(blocks)[rng.choice(len(blocks), 1024, replace=False)]
    return np.asarray(blocks).reshape(-1, 3)


def fit_weights(blocks):
    """Fit three nonnegative affinity weights with equal weight per training query."""
    blocks = [b for b in blocks if len(b)]
    if not blocks:
        raise ValueError("No eligible cross-section training segments")

    def objective(w):
        scores = [b @ w for b in blocks]
        value = np.mean([np.logaddexp(0, -z).mean() for z in scores]) + 0.01 * (w @ w)
        grad = np.mean([-b.T @ expit(-z) / len(z) for b, z in zip(blocks, scores)], axis=0)
        return value, grad + 0.02 * w

    result = minimize(objective, np.ones(3), jac=True, bounds=[(0, 10)] * 3, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x
