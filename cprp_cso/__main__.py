"""Infer a single fault surface from a 128-cube and local prompts."""

import argparse
import json
import os
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True, help="Frozen model directory")
    parser.add_argument("--cube", type=Path, required=True, help="Raw seismic cube (.npy)")
    parser.add_argument("--prompts", type=Path, required=True, help="Local input prompts (.json)")
    parser.add_argument("--out", type=Path, required=True, help="New .npz file")
    parser.add_argument("--seed", type=int, default=2026, choices=(2026, 2027, 2028))
    parser.add_argument("--device", default="cuda:0", help="Torch device, e.g. cuda:0 or cpu")
    args = parser.parse_args()
    if args.out.suffix.lower() != ".npz" or args.out.exists():
        parser.error("--out must be a new .npz file")
    prompts = json.loads(args.prompts.read_text(encoding="utf-8-sig"))
    if (not isinstance(prompts, dict) or "initial" not in prompts
            or set(prompts) - {"initial", "clicks"}):
        parser.error("Provide only the initial stroke and optional clicks")
    cube = np.load(args.cube, allow_pickle=False)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from .model import CPRPCSO

    model = CPRPCSO(args.assets, seed=args.seed, device=args.device)
    result = model.infer(cube, prompts["initial"], prompts.get("clicks", []))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream:
        np.savez_compressed(stream, **result)
    print(args.out)


if __name__ == "__main__":
    main()
