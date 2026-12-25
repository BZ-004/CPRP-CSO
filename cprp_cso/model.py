"""Frozen SAM-Med3D feature extraction and the CPRP-CSO inference path."""

import hashlib
import importlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from .head import GEO_CHANNELS, ResidualHead, normalize, predict
from .surface import anchors, correct, points, validate_stroke


def normalize_cube(raw):
    """Standardize nonempty traces and retain zero padding."""
    raw = np.asarray(raw, dtype=np.float32)
    if raw.shape != (128, 128, 128) or not np.isfinite(raw).all():
        raise ValueError("Expected a finite [section, crossline, sample] 128-cube")
    valid = np.broadcast_to(np.any(raw != 0, axis=2)[..., None], raw.shape)
    if not valid.any():
        raise ValueError("Empty seismic cube")
    values = raw[valid]
    image = np.clip((raw - values.mean()) / max(float(values.std()), 1e-6), -5, 5)
    image[~valid] = 0
    return image


@torch.no_grad()
def prompt_permutation(encoder, tolerance=2e-5):
    """Recover sparse prompt axis order from the dense positional encoding."""
    size = tuple(encoder.input_image_size)
    grid = tuple(encoder.image_embedding_size)
    if size != (128, 128, 128) or len(grid) != 3 or len(set(grid)) != 1 or grid[0] < 4:
        raise ValueError("Unexpected prompt grid")
    dense = encoder.get_dense_pe()
    probes = list(itertools.product((0, 1, grid[0] - 2, grid[0] - 1), repeat=3))
    indices = torch.tensor(probes, device=dense.device, dtype=torch.long)
    expected = dense[0, :, indices[:, 0], indices[:, 1], indices[:, 2]].T
    scale = dense.new_tensor(size) / dense.new_tensor(grid)
    centers = (indices.to(dense.dtype) + 0.5) * scale
    matches = []
    for axes in itertools.permutations(range(3)):
        encoded = encoder.pe_layer.forward_with_coords(centers[:, axes][None], size)[0]
        if (encoded - expected).abs().max().item() <= tolerance:
            matches.append(axes)
    if len(matches) != 1:
        raise ValueError(f"Cannot determine a unique prompt axis order: {matches}")
    axes = matches[0]
    coords = centers[:, axes][None] - 0.5
    labels = torch.ones(coords.shape[:2], device=coords.device, dtype=torch.long)
    sparse = encoder._embed_points(coords, labels, pad=False)
    error = (sparse[0] - encoder.point_embeddings[1].weight - expected).abs().max().item()
    if not error <= tolerance:
        raise ValueError("Sparse and dense prompt encodings disagree")
    return axes


def _check_assets(root, seed):
    """If present, use the paper manifest to verify only inference dependencies."""
    required = ["settings.json", "backbone.pt", f"head_{seed}.pt",
                "upstream/segment_anything/build_sam3D.py"]
    for name in required:
        if not (root / name).is_file():
            raise FileNotFoundError(f"Missing inference asset: {root / name}")
    manifest = root / "manifest.json"
    if not manifest.is_file():
        return
    metadata = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if metadata["schema"] != "thebe-paper-assets-1":
        raise ValueError("Unexpected model manifest")
    files = metadata["files"]
    required.extend(name for name in files if name.startswith("upstream/") and name.endswith(".py"))
    for name in sorted(set(required)):
        path = (root / name).resolve(strict=True)
        if root not in path.parents:
            raise ValueError("Asset path outside model directory")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != files.get(name):
            raise ValueError(f"Manifest mismatch for {name}")


def _backbone(upstream):
    # Use the matching SAM-Med3D release, including its own supporting modules.
    sys.path.insert(0, str(upstream))
    try:
        builder = importlib.import_module("segment_anything.build_sam3D")
        if upstream not in Path(builder.__file__).resolve().parents:
            raise ImportError("A different segment_anything module was already imported")
        return builder.sam_model_registry3D["vit_b_ori"](checkpoint=None)
    finally:
        sys.path.pop(0)


class CPRPCSO:
    """Load one frozen model and reuse it for multiple target faults."""

    def __init__(self, assets, seed=2026, device="cuda:0"):
        root = Path(assets).resolve()
        _check_assets(root, seed)
        config = json.loads((root / "settings.json").read_text(encoding="utf-8-sig"))
        self.weights = np.asarray(config["weights"][str(seed)], dtype=float)
        self.chunk = int(config["infer_rows"])
        if self.weights.shape != (3,) or not np.isfinite(self.weights).all() or self.chunk < 1:
            raise ValueError("Invalid graph coefficients or inference batch size")
        self.device = device
        torch.manual_seed(seed)
        torch.set_num_threads(config["cpu_threads"])
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        frozen = torch.load(root / "backbone.pt", map_location="cpu", weights_only=True)
        self.sam = _backbone((root / "upstream").resolve())
        self.sam.load_state_dict(frozen["sam"], strict=True)
        width, channels = frozen["adapter"]["0.weight"].shape[:2]
        self.adapter = nn.Sequential(
            nn.Conv3d(channels, width, 1), nn.GroupNorm(4, width), nn.GELU(),
            nn.Conv3d(width, channels, 1),
        )
        self.adapter.load_state_dict(frozen["adapter"], strict=True)
        state = torch.load(root / f"head_{seed}.pt", map_location="cpu", weights_only=True)
        hidden, dim = state["body.0.weight"].shape
        self.head = ResidualHead(dim - GEO_CHANNELS, hidden)
        self.head.load_state_dict(state, strict=True)
        for module in (self.sam, self.adapter, self.head):
            module.to(device).eval().requires_grad_(False)
        self.prompt_axes = prompt_permutation(self.sam.prompt_encoder)

    @torch.no_grad()
    def features(self, image, segments):
        """Return normalized [1, C, 32, 32, 32] decoder features."""
        _, line = normalize(segments)
        raw = torch.from_numpy(image.copy()).to(self.device)[None, None]
        emb = self.sam.image_encoder(raw)
        emb = emb + self.adapter(emb)
        coords = torch.tensor([line], device=self.device, dtype=emb.dtype)
        coords = coords[..., list(self.prompt_axes)]
        labels = torch.ones(coords.shape[:2], device=self.device, dtype=torch.long)
        encoder = self.sam.prompt_encoder
        sparse, dense = encoder(points=(coords, labels), boxes=None,
                                masks=emb.new_zeros((1, 1, 32, 32, 32)))
        captured = []
        decoder = self.sam.mask_decoder
        hook = decoder.output_upscaling.register_forward_hook(
            lambda module, inputs, output: captured.append(output)
        )
        try:
            decoder(image_embeddings=emb, image_pe=encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                    multimask_output=False)
        finally:
            hook.remove()
        if len(captured) != 1:
            raise RuntimeError("Expected one decoder feature volume")
        value = captured[0].float()
        if (value.ndim != 5 or value.shape[0] != 1 or tuple(value.shape[2:]) != (32, 32, 32)
                or not torch.isfinite(value).all()):
            raise ValueError("Invalid decoder features")
        mean = value.mean((2, 3, 4), keepdim=True)
        std = value.std((2, 3, 4), keepdim=True, unbiased=False).clamp_min(1e-6)
        return ((value - mean) / std).clamp(-8, 8)

    def infer(self, raw, stroke, clicks=()):
        """Trace one target using its initial stroke and optionally two corrective clicks."""
        line = validate_stroke(stroke)
        clicks = points(clicks).tolist()
        if clicks:
            if len(clicks) != 2 or clicks[0][0] == clicks[1][0]:
                raise ValueError("Use zero clicks or two clicks on distinct sections")
            anchors(line + clicks)
        image = normalize_cube(raw)
        features = self.features(image, [line])
        a = predict(self.head, features, [line], chunk=self.chunk)
        if not clicks:
            return {"A": a, "start": a.copy(), "full": a.copy(), "mask": np.zeros_like(a, bool)}
        return correct(image, features[0].cpu().numpy(), a, line, clicks, self.weights)
