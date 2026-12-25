# CPRP-CSO

Cross-profile residual propagation and constrained surface optimization for interactive 3D seismic fault interpretation.

The input is one raw seismic cube and one ordered stroke identifying a target fault. Two optional clicks on distinct sections correct the surface. Each run returns one crossline coordinate per section and vertical sample. The representation assumes a single-valued surface.

## Run

Use Python 3.10+ with NumPy, SciPy, PyTorch and the dependencies of the matching SAM-Med3D implementation. The recorded inference environment used Python 3.11, PyTorch 2.9.1 and NumPy 2.4.6. In a new environment, install a build of PyTorch suitable for your hardware before installing the remaining dependencies from `requirements.txt`.

Supply the trained assets separately. The existing paper asset directory is accepted directly. Inference reads these files for seed 2026.

```text
assets/
  backbone.pt                 # SAM-Med3D and embedding adapter state dictionaries
  head_2026.pt                # residual scoring head
  settings.json               # weights["2026"], infer_rows, cpu_threads
  upstream/                   # matching SAM-Med3D source and supporting modules
    segment_anything/
      build_sam3D.py
```

Use a trusted upstream folder containing the original `vit_b_ori` builder. The backbone checkpoint must contain the keys `sam` and `adapter`. A generic SAM checkpoint alone cannot produce the paper model. If the original `manifest.json` is present, the loader checks the selected inference assets against it. The original training and evaluation panels are unnecessary for prediction.

Run from the directory containing this README. Replace the example prompts with coordinates for your cube.

```bash
python -m cprp_cso --assets assets --cube cube.npy --prompts prompts.example.json --seed 2026 --device cuda:0 --out surfaces.npz
```

Use `--device cpu` for CPU execution. Choose 2026, 2027 or 2028 with the corresponding head and graph coefficients. The output path must be new.

## Data conventions

- `cube.npy` contains raw amplitudes of shape `(128, 128, 128)` in **section, crossline, sample** order. All coordinates are zero-based and local to the cube.
- `initial` contains at least two points on one section, ordered by consecutive sample indices. Each point is `[section, crossline, sample]`.
- `clicks` is empty or contains exactly two points on different sections. A click cannot contradict an initial pick. Keep evaluation references separate.
- `surfaces.npz` stores four arrays of shape `(128, 128)`. Read a crossline as `X[section, sample]`.

| Key | Meaning |
| --- | --- |
| `A` | Initial surface decoded from the prompt-conditioned feature volume |
| `start` | Propagated surface with the initial stroke and clicks fixed |
| `full` | Final constrained surface |
| `mask` | Boolean propagation corridor, including any anchors inside it |

With no corrective clicks, `start` and `full` equal `A` and the mask is empty.

## Algorithm

1. `model.py` standardizes amplitudes on nonempty traces, checks prompt alignment and extracts the frozen decoder features. `head.py` combines the geometric prior with learned residual scores and decodes each section by dynamic programming.
2. `surface.propagate` interpolates the two click residuals in section–sample coordinates scaled by 16 and 32. The displacement decays quadratically with distance from the segment.
3. `evidence.py` evaluates target similarity and local seismic evidence. The graph is sampled on the raw propagated proposal **before** restoring historical locks. The initial solver state `start` includes those locks.
4. `surface.solve` alternates checkerboard updates until no positions change or 60 sweeps are reached. The initial stroke, clicks and exterior of the corridor remain fixed.

## Learning components

`training.py` provides the final scoring-head loss, supervised update loop, matched and shifted segment sampling, and nonnegative affinity fitting. Dataset preparation and training records are external.

- `fit_head(model, start_state, batches, load_case)` returns a new scoring head. Supply the initial state dictionary, the ordered training schedule, and a callable returning `(raw_cube, prompt_segments, correction_segment)` for a training query. Each batch contains `query_id`, `phase`, `mirrored` and `augmented_points`. The recorded schedule uses 256 updates of 32 labeled rows. Coordinates in `augmented_points` already reflect any mirroring.
- For each training query, call `train_pairs` on the normalized cube, normalized decoder features of shape `(C,32,32,32)`, labeled triples, initial stroke and one shared seeded NumPy generator. Pass the resulting per-query arrays to `fit_weights` to obtain the decoder, left-waveform and right-waveform coefficients, in that order.

This source distribution excludes checkpoints, third-party model code, training data and experiment-specific reporting. The learned components require the matching assets for numerical reproduction.
