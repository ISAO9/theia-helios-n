# THEIA / HELIOS-N

**Timing-safe, label-free denoising of three-component seismograms.**
IVXA, Japan.

This repository contains **HELIOS-N**, a self-supervised (Noise2Noise)
three-component (3C) seismic denoiser, together with a supervised baseline, two
self-supervised ablations, an arrival-timing-bias diagnostic, and a downstream
detection experiment. It reproduces the results and figures of the accompanying
manuscript (`paper/`). HELIOS-N is designed as a **detection / weak-event
front-end**: it improves the signal-to-noise ratio and weak-event detection
without a clean training target, while preserving arrival timing.

`HELIOS` is a small denoiser family; this release focuses on **HELIOS-N**:

| module   | geometry                      | status                         |
|----------|-------------------------------|--------------------------------|
| HELIOS-N | surface geophone (3C)         | this release (Scripts 03–06)   |
| HELIOS-D | dense DAS (spatial blind-trace) | prototype (Script 02)        |
| HELIOS-B | borehole array                | planned                        |

---

## Environment (uv)

```bash
uv sync                                            # create .venv + install deps
uv run python src/03_helios_n_selfsup_3c.py --validate --data synthetic  # smoke check
```

`uv sync` reads `pyproject.toml` (Python >= 3.10; interpreter pinned in
`.python-version`). PyTorch resolves to the correct wheel for your platform
(macOS arm64 / Linux) automatically.

---

## Project layout

```
THEIA/
|-- src/       numbered scripts, each with a docstring header
|-- data/      inputs + metrics JSON (put STEAD chunks here)
|-- PDF/       all figures (white background, English labels)
|-- models/    best-checkpoint model weights
|-- pyproject.toml
`-- README.md
```

---

## Scripts

### 01 - architecture / design sheet
```bash
uv run python src/03_helios_n_selfsup_3c.py --preset smoke --data synthetic --only selfsup --ssl_mode n2n
# -> PDF/01_THEIA_architecture_design.pdf
```

### 02 - HELIOS-D : self-supervised DAS denoiser (dense spatial blind-trace)
```bash
uv run python src/02_helios_selfsup_denoise.py --preset smoke --data synthetic
uv run python src/02_helios_selfsup_denoise.py --preset paper --data real \
      --data_dir data/das_windows --data_key data
```

### 03 - HELIOS-N : self-supervised 3C surface-geophone denoiser (v2)
Noise2Self / j-invariant on the 3C STFT with a 3C-polarization self-supervision
path; validated preprocess_stead (1-45 Hz zero-phase bandpass + per-channel
MAD); a timing-bias diagnostic (the pick-timing failure mode) + bandpass-only
reference; DeepDenoiser-style supervised baseline.

```bash
uv run python src/03_helios_n_selfsup_3c.py --preset smoke --data synthetic

# 1) validate the loader on your REAL STEAD files first (no training):
uv run python src/03_helios_n_selfsup_3c.py --validate --preset paper \
      --data stead --stead_hdf5 data/stead/chunk1.hdf5 \
      --stead_csv data/stead/chunk1.csv

# 2) paper run (optionally draw noise from a separate chunk):
uv run python src/03_helios_n_selfsup_3c.py --preset paper --data stead \
      --stead_hdf5 data/stead/chunk1.hdf5 --stead_csv data/stead/chunk1.csv \
      --stead_noise_hdf5 data/stead/chunk3.hdf5 \
      --stead_noise_csv data/stead/chunk3.csv
```

STEAD format (Mousavi et al. 2019): HDF5 `f["data"][trace_name]`, each trace
`(samples, 3)` col order E,N,Z; CSV with `trace_name`, `trace_category`
(`earthquake_local` / `noise`), `p_arrival_sample`, `s_arrival_sample`. 100 Hz.

---

## Speed / device

Device is auto-selected **CUDA > MPS (Apple Silicon) > CPU**. On a Mac, force the
GPU and enable the op-fallback so any unsupported op runs on CPU transparently:

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
uv run python src/03_helios_n_selfsup_3c.py --preset paper --data stead \
      --device mps --val_every 5 \
      --stead_hdf5 data/stead/chunk1.hdf5 --stead_csv data/stead/chunk1.csv
```

CPU is only for the smoke self-test -- a 25 M-param paper run on CPU is
impractical. Speed knobs: `--device {auto,cuda,mps,cpu}`, `--val_every N`
(skip the costly j-invariant validation between epochs), `--n_train`,
`--batch_size`, `--base_ch`, `--num_workers`, `--epochs`. Fastest option is a
CUDA GPU (e.g. Colab A100).

## Notes

- `--preset smoke` is a fast CPU self-test that only validates the pipeline
  end-to-end. Scientific numbers come from `--preset paper` on a GPU.
- Denoising is a detection / weak-event front-end. Keep timing-critical picks on
  bandpass-only or bias-correct downstream; the timing-bias diagnostic in
  Script 03 monitors this.
- Figures: white background, English labels, legends placed in the margin.

## Background and prior art
The label-free training uses Noise2Noise (Lehtinen et al., 2018; DAS-N2N, Lapins
et al., 2024). The blind-masking ablations follow Noise2Self (Batson & Royer,
2019) and jDAS (van den Ende et al., 2023). STEAD is from Mousavi et al. (2019).
See `paper/` and `REFERENCES.md` for the full bibliography.

---

## Citation

If you use this code, please cite the archived release:

> Kurosawa, I. (2026). *THEIA / HELIOS-N: timing-safe, label-free denoising of three-component seismograms* (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.21397829

(Replace the DOI once minted; see `docs/RELEASE_AND_DOI.md`.) The accompanying
manuscript is in `paper/`.

## Data

This repository does **not** redistribute STEAD. Download it from its official
source (Mousavi et al., 2019) and point the scripts at your local copy via the
`--stead_hdf5 / --stead_csv / --stead_noise_hdf5 / --stead_noise_csv` flags.
Trained model weights are attached to the GitHub Release / Zenodo record, not to
the git tree.

## License

MIT License — Copyright (c) 2026 Isao Kurosawa (IVXA, Japan). See `LICENSE`.
The manuscript and figures in `paper/` accompany the software under the same
release.

## Author

Isao Kurosawa — IVXA, Japan.
