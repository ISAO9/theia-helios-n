# Copyright (c) 2026 Isao Kurosawa (IVXA, Japan).
# SPDX-License-Identifier: MIT
"""
03_helios_n_selfsup_3c.py
===============================================================================
HELIOS-N  -  THEIA L0 self-supervised 3-COMPONENT surface-geophone denoiser.

WHY A DIFFERENT DESIGN FROM DAS (Script 02)
-------------------------------------------
Script 02 (HELIOS-D) exploits DENSE SPATIAL coherence (blind-trace across
closely-spaced DAS channels). Surface geophone NETWORKS are spatially sparse
and irregular, so "predict a station from its neighbours" breaks. But geophones
give TWO coherence levers DAS lacks:

  (1) 3-COMPONENT POLARIZATION.  Z/N/E observe the SAME source wavefield
      projected onto orthogonal axes (P linear along the ray, S transverse),
      while local instrument / wind / cultural noise is largely
      component-INDEPENDENT.  => a masked component's signal is predictable
      from the other two; its noise is not.
  (2) TIME-FREQUENCY STRUCTURE.  Signal occupies structured T-F regions;
      incoherent noise does not.

METHOD  (self-supervised, NO clean labels)  --  v3
--------------------------------------------------
PRIMARY = NOISE2NOISE (`--ssl_mode n2n`, default). For each earthquake we form
TWO independent noisy realisations (same event, two independent real STEAD noise
draws): x_a = s + n_a, x_b = s + n_b. The network is trained f(x_a) -> x_b.
Because n_b is zero-mean and independent, the MSE optimum is E[x_b | x_a] = s,
the clean signal (Lehtinen et al. 2018) -- so f learns to denoise WITHOUT ever
seeing a clean target. Deployable on field data where clean references do not
exist. Inference is a single forward pass (no blind tiling needed).

ABLATIONS (documented negatives):
  * `--ssl_mode polar` : blind one whole component, reconstruct it from the other
    two (polarization). For 3C single-station this is UNDER-DETERMINED (only 3
    channels, rank-1/2 structure) and denoises weakly (~0 dB) -- unlike DAS,
    where blind-trace works because there are many spatially-coherent channels.
  * `--ssl_mode tf`    : donut/dilated T-F blind-spot. STFT 50% overlap
    correlates neighbouring bins, so naive T-F blind-spot leaks noise (~0 dB);
    the donut widens the hole but the lever stays weak for 3C.
These ablations are the honest core of the design argument: N2N is what works.

BASELINE  (for an honest comparison the reviewer will demand)
-------------------------------------------------------------
A DeepDenoiser-style SUPERVISED baseline (Zhu, Mousavi & Beroza 2019): same
backbone, sees clean+noise pairs, predicts a per-component ratio mask against
the clean target. We report whether the LABEL-FREE N2N approaches it.

HONEST LIMITS
-------------
Noise that is itself 3C-correlated (tilt, some teleseismic coda) survives; SNR
gain is reported P vs S SEPARATELY because P is weaker / less favourably
polarized on many instruments.

DATA
----
  --data synthetic : self-contained 3C generator with CORRECT polarization
                     (linear P along a random ray, transverse S) + component-
                     independent noise + a small correlated component; ships a
                     clean ground truth for honest SNR-gain measurement.
  --data stead     : STEAD (Mousavi et al. 2019) HDF5 + CSV. Earthquake traces
                     as signal, STEAD noise traces mixed in for the supervised
                     baseline. Point --stead_hdf5 / --stead_csv at the files.

OUTPUTS
-------
  models/helios_n_selfsup_best.pt , models/helios_n_supervised_best.pt
  PDF/03_helios_n_example_3c.pdf         (3C waveforms: noisy/denoised/clean)
  PDF/03_helios_n_spectrograms.pdf       (one component: noisy/denoised/clean)
  PDF/03_helios_n_hodogram.pdf           (particle motion: polarization restored)
  PDF/03_helios_n_snr_gain.pdf           (self-sup vs supervised, P vs S)
  PDF/03_helios_n_timing_bias.pdf        (Utah-FORGE timing-bias diagnostic)
  PDF/03_helios_n_training_curves.pdf
  data/03_helios_n_metrics.json
  (all figures: white background, English labels, legends in the margin)

CONVENTIONS: uv venv ; numbered script + docstring ; figures->PDF (white bg,
English, margin legends) ; best-checkpoint to models/ ; honest negatives.
Affiliation: IVXA, Japan.

BACKGROUND AND PRIOR ART
------------------------
  * Preprocessing: 100 Hz native, 5% cosine taper, 1-45 Hz 4th-order Butterworth
    (zero-phase), per-channel robust MAD normalisation. Sampling-rate / band
    mismatch destroys generalisation, so the band and rate are held fixed.
  * jDAS (van den Ende et al. 2023) and Noise2Self (Batson & Royer 2019,
    J-invariance) are the theoretical basis for the blind-masking ablations.
  * Noise2Noise (Lehtinen et al. 2018; DAS-N2N, Lapins et al. 2024) is the basis
    for the label-free training used here, adapted to single-station 3C data.
  * Timing motivation: in DAS microseismic monitoring, a fine-tuned
    self-supervised denoiser has been observed to introduce a ~138 ms systematic
    pick-timing bias; bandpass-only was preferable for moveout picking. Hence
    denoising is treated as a detection / weak-event front-end and decoupled
    from timing-critical picking.

KEY DESIGN POINTS (this file)
-----------------------------
  (a) preprocess (taper + 1-45 Hz zero-phase bandpass + per-channel MAD) applied
      identically to synthetic and STEAD;
  (b) TIMING-BIAS DIAGNOSTIC: cross-correlation lag (ms) of denoised vs clean in
      the P and S windows -- the pick-timing failure mode, measured explicitly;
  (c) BANDPASS-ONLY reference (zero-phase, zero timing bias by construction) as
      the honest three-way comparison HELIOS-N / supervised / bandpass-only;
  (d) HELIOS-N repositioned as a detection / weak-event front-end; picks stay on
      bandpass or are bias-corrected downstream (THEIA L0 vs L2 separation).


RUN
---
  uv run python src/03_helios_n_selfsup_3c.py --preset smoke --data synthetic

  # 1) validate the loader on your REAL STEAD files first (no training):
  uv run python src/03_helios_n_selfsup_3c.py --validate --preset paper \
        --data stead --stead_hdf5 data/stead/chunk1.hdf5 \
        --stead_csv data/stead/chunk1.csv

  # 2) paper run. If your chunk is EARTHQUAKE-ONLY (e.g. STEAD chunk2, no noise
  #    category), noise is auto-built from pre-P background (noise_mode=pre_event):
  uv run python src/03_helios_n_selfsup_3c.py --preset paper --data stead \
        --device mps --val_every 5 \
        --stead_hdf5 /path/to/stead/chunk2.hdf5 \
        --stead_csv  /path/to/stead/chunk2.csv
  #    If you also have a noise chunk (e.g. chunk1), use it explicitly:
  #        --stead_noise_hdf5 chunk1.hdf5 --stead_noise_csv chunk1.csv --noise_mode chunk
===============================================================================
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import signal as ss
import matplotlib
import warnings as _warnings

# benign MPS/CPU torch.stft scratch-buffer deprecation notice; output is correct
_warnings.filterwarnings("ignore", message=".*output with one or more elements was resized.*")

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR, DATA_DIR, MODEL_DIR = ROOT / "PDF", ROOT / "data", ROOT / "models"
for d in (PDF_DIR, DATA_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)

WHITE = "white"
COMP_NAMES = ["Z", "N", "E"]


# --------------------------------------------------------------------------- #
# Config                                                                       #
# --------------------------------------------------------------------------- #
def pick_device() -> str:
    """Prefer CUDA, then Apple-Silicon MPS (Metal GPU), else CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and \
            torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class Config:
    data: str = "synthetic"          # synthetic | stead
    stead_hdf5: str = ""             # signal source (earthquake_local)
    stead_csv: str = ""
    stead_noise_hdf5: str = ""       # optional separate noise source (e.g. chunk3)
    stead_noise_csv: str = ""
    stead_signal_category: str = "earthquake_local"
    noise_mode: str = "auto"         # auto | chunk | pre_event (pre-P background)
    fs: float = 100.0
    trace_len: int = 6000            # samples (60 s @ 100 Hz, STEAD-like)
    freqmin: float = 1.0             # preprocess band
    freqmax: float = 45.0
    taper_pct: float = 0.05
    n_fft: int = 100
    hop: int = 50
    n_train: int = 20000
    n_val: int = 2000
    # self-supervised blind grid over T-F
    grid_f: int = 3
    grid_t: int = 3
    p_comp_dropout: float = 0.35     # (legacy tf-mode) prob. of zeroing a component
    # v3 self-supervision
    ssl_mode: str = "n2n"            # n2n (Noise2Noise, recommended) | polar | tf
    p_polar: float = 0.7             # prob. of the polarization task vs donut-T-F task
    donut_radius: int = 2            # exclude a ring of this radius around blinded bins
    # model
    base_ch: int = 48
    depth: int = 4
    attn_bottleneck: bool = True
    # optim
    epochs: int = 60
    batch_size: int = 32
    lr: float = 2.0e-4
    weight_decay: float = 1.0e-4
    grad_clip: float = 1.0
    warmup_frac: float = 0.05
    target_snr_db: float = 0.0       # synthetic mixing SNR (mean)
    # misc
    seed: int = 1234
    num_workers: int = 4
    device: str = field(default_factory=pick_device)
    amp: bool = False                # OFF by default: fp16 overflows N2N regression
    val_every: int = 1               # run the (costly) j-invariant val every N ep


def smoke(c: Config) -> Config:
    c.trace_len = 2000
    c.n_fft, c.hop = 64, 32
    c.n_train, c.n_val = 96, 24
    c.base_ch, c.depth, c.attn_bottleneck = 16, 2, False
    c.epochs, c.batch_size = 5, 8
    c.num_workers, c.amp = 0, False
    return c


def set_seed(s):
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# --------------------------------------------------------------------------- #
# STFT helpers (differentiable, invertible) : 3C wave <-> 6-ch (re,im) image   #
# --------------------------------------------------------------------------- #
def make_window(n_fft, device):
    return torch.hann_window(n_fft, device=device)


def stft3c(wav, n_fft, hop, win):
    """wav (B,3,L) -> spec (B,6,F,T) as [Zr,Zi,Nr,Ni,Er,Ei], amplitude-scaled
    to O(1) for well-conditioned regression (undone exactly in istft3c)."""
    B, C, L = wav.shape
    x = wav.reshape(B * C, L)
    S = torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=n_fft,
                   window=win, center=True, return_complex=True)   # (B*C,F,T)
    Fr, T = S.shape[-2], S.shape[-1]
    S = S.reshape(B, C, Fr, T) / math.sqrt(n_fft)
    out = torch.stack([S.real, S.imag], dim=2).reshape(B, C * 2, Fr, T)
    return out


def istft3c(spec, n_fft, hop, win, length):
    """spec (B,6,F,T) -> wav (B,3,L). Inverts the stft3c amplitude scaling."""
    B, C2, Fr, T = spec.shape
    C = C2 // 2
    s = spec.reshape(B, C, 2, Fr, T) * math.sqrt(n_fft)
    comp = torch.complex(s[:, :, 0], s[:, :, 1]).reshape(B * C, Fr, T)
    w = torch.istft(comp, n_fft=n_fft, hop_length=hop, win_length=n_fft,
                    window=win, center=True, length=length)
    return w.reshape(B, C, length)


# --------------------------------------------------------------------------- #
# Synthetic 3C generator with CORRECT polarization                             #
# --------------------------------------------------------------------------- #
def ricker(n, dt, f0):
    t = (np.arange(n) - n // 2) * dt
    a = (np.pi * f0 * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


def _colored(L, rng, lo, hi, fs):
    w = rng.standard_normal(L)
    W = np.fft.rfft(w)
    f = np.fft.rfftfreq(L, 1 / fs)
    band = np.clip(((f >= lo) & (f <= hi)).astype(float) + 0.05, 0, 1)
    out = np.fft.irfft(W * band, n=L)
    return out / (out.std() + 1e-8)


# --------------------------------------------------------------------------- #
# preprocess pipeline: taper + zero-phase bandpass + per-channel MAD           #
# bandpass 1-45 Hz + per-channel robust MAD. Applied identically to synthetic  #
# and STEAD so the model sees one consistent front-end.                        #
# --------------------------------------------------------------------------- #
_SOS_CACHE = {}


def _sos(freqmin, freqmax, fs, order=4):
    key = (freqmin, freqmax, fs, order)
    if key not in _SOS_CACHE:
        _SOS_CACHE[key] = ss.butter(order, [freqmin, freqmax], btype="band",
                                    fs=fs, output="sos")
    return _SOS_CACHE[key]


def _taper(L, pct=0.05):
    t = np.ones(L, np.float32)
    n = max(1, int(L * pct))
    win = np.hanning(2 * n).astype(np.float32)
    t[:n] = win[:n]; t[-n:] = win[n:]
    return t


def bandpass_zerophase(a, cfg):
    """(3,L) zero-phase Butterworth bandpass after a cosine taper."""
    tap = _taper(a.shape[1], cfg.taper_pct)
    a = (a - a.mean(axis=1, keepdims=True)) * tap[None]
    sos = _sos(cfg.freqmin, cfg.freqmax, cfg.fs)
    return ss.sosfiltfilt(sos, a, axis=1).astype(np.float32)


def per_channel_mad(a, eps=1e-8):
    med = np.median(a, axis=1, keepdims=True)
    mad = np.median(np.abs(a - med), axis=1, keepdims=True)
    return (1.4826 * mad + eps).astype(np.float32)


def preprocess_and_mix(clean_raw, noise_raw, cfg):
    """
    Taper+bandpass clean & noise (linear, so equivalent to filtering the mix),
    add them, and co-normalise BOTH by the NOISY per-channel MAD so the pair
    stays on one scale (SNR remains meaningful). Returns (clean, noisy) (3,L).
    """
    cb = bandpass_zerophase(clean_raw, cfg)
    nb = bandpass_zerophase(noise_raw, cfg)
    noisy = cb + nb
    mad = per_channel_mad(noisy)              # from the noisy record
    clean = np.clip(cb / mad, -20.0, 20.0)    # bound rare spikes (fp32-safe)
    noisy = np.clip(noisy / mad, -20.0, 20.0)
    return clean.astype(np.float32), noisy.astype(np.float32)


def bandpass_only(noisy, cfg):
    """Zero-phase bandpass 'denoiser' baseline (timing reference).
    Input is already in-band+normalised, so this is an identity reference with,
    by construction, ZERO timing bias -- the honest yardstick for HELIOS-N."""
    return noisy


def make_synth_3c(cfg: Config, rng):
    """Return clean(3,L), noisy(3,L), phase(L) with 1=P window, 2=S window."""
    L, fs, dt = cfg.trace_len, cfg.fs, 1.0 / cfg.fs
    clean = np.zeros((3, L), np.float32)
    phase = np.zeros(L, np.float32)

    # ray direction (unit): random azimuth + incidence
    az = rng.uniform(0, 2 * np.pi)
    inc = rng.uniform(np.deg2rad(10), np.deg2rad(70))
    d = np.array([np.cos(inc),                      # Z
                  np.sin(inc) * np.cos(az),         # N
                  np.sin(inc) * np.sin(az)], np.float32)
    d /= np.linalg.norm(d) + 1e-8
    # a transverse direction for S (in plane perpendicular to d)
    tmp = np.array([0, 0, 1.0], np.float32) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0], np.float32)
    s = np.cross(d, tmp); s /= np.linalg.norm(s) + 1e-8

    tP = rng.uniform(0.25, 0.5) * L
    vpvs = rng.uniform(1.6, 1.8)
    tS = tP + (tP * (vpvs - 1)) * rng.uniform(0.6, 1.2)

    for kind, t0, vec, f0, amp in (
        ("P", tP, d, rng.uniform(6, 14), rng.uniform(0.35, 0.6)),   # P weaker
        ("S", tS, s, rng.uniform(3, 8),  rng.uniform(0.8, 1.3)),    # S stronger
    ):
        wlen = int(rng.uniform(0.4, 0.9) * fs); wlen += wlen % 2
        wav = ricker(wlen, dt, f0).astype(np.float32)
        lo = int(t0) - wlen // 2
        if lo < 0 or lo + wlen > L:
            continue
        for c in range(3):
            clean[c, lo:lo + wlen] += amp * vec[c] * wav
        phase[lo:lo + wlen] = 1.0 if kind == "P" else 2.0

    # signal power for SNR scaling; noise drawn separately (see make_noise_3c)
    sigp = float(np.mean(clean ** 2)) + 1e-12
    return clean.astype(np.float32), phase, sigp


def make_noise_3c(cfg, rng, sigp):
    """One INDEPENDENT 3C noise realisation scaled to a random SNR vs sigp.
    Used twice (independent draws) to form Noise2Noise pairs."""
    L, fs = cfg.trace_len, cfg.fs
    incoh = np.stack([_colored(L, rng, 1, 20, fs) for _ in range(3)]).astype(np.float32)
    common = _colored(L, rng, 0.5, 8, fs).astype(np.float32)
    noise = 0.8 * incoh + 0.2 * common[None]
    noise /= (noise.std() + 1e-8)
    snr = 10 ** ((cfg.target_snr_db + rng.uniform(-3, 3)) / 10)
    return (math.sqrt(sigp / snr) * noise).astype(np.float32)


class SyntheticDS(Dataset):
    def __init__(self, n, cfg, seed):
        self.n, self.cfg = n, cfg
        self.seeds = np.random.default_rng(seed).integers(0, 2**31 - 1, n)

    def __len__(self): return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng(int(self.seeds[i]))
        clean_raw, phase, sigp = make_synth_3c(self.cfg, rng)
        # two INDEPENDENT noise realisations (Noise2Noise pair)
        na = make_noise_3c(self.cfg, rng, sigp)
        nb = make_noise_3c(self.cfg, rng, sigp)
        clean, noisy = preprocess_and_mix(clean_raw, na, self.cfg)
        _, noisy2 = preprocess_and_mix(clean_raw, nb, self.cfg)
        return (torch.from_numpy(noisy), torch.from_numpy(clean),
                torch.from_numpy(phase), torch.from_numpy(noisy2))


class SteadDS(Dataset):
    """
    STEAD loader (Mousavi et al. 2019), aligned to the real file format:

      * HDF5 layout : f["data"][trace_name]  -> array (samples, 3) col order E,N,Z
      * CSV columns : trace_name, trace_category ("earthquake_local"/"noise"),
                      p_arrival_sample, s_arrival_sample
      * native 100 Hz, 6000 samples (60 s) per trace

    Signal = earthquake traces (clean-ish target). For the supervised baseline
    and realistic mixing, a STEAD *noise* trace is added. Noise may come from a
    SEPARATE file (chunk3-style) via cfg.stead_noise_hdf5/_csv, matching the
    "mix both" strategy validated earlier; otherwise the "noise" category of the
    signal CSV is used. Components are reordered E,N,Z -> Z,N,E to match COMP_NAMES.
    """
    def __init__(self, cfg, split, seed):
        import pandas as pd
        self.cfg = cfg
        self.sig_h5 = cfg.stead_hdf5
        self.noi_h5 = cfg.stead_noise_hdf5 or cfg.stead_hdf5
        df = pd.read_csv(cfg.stead_csv, low_memory=False)
        eq = df[df.trace_category == cfg.stead_signal_category].reset_index(drop=True)
        n = cfg.n_train if split == "train" else cfg.n_val
        seed_split = seed if split == "train" else seed + 101
        self.ev = eq.sample(min(n, len(eq)), random_state=seed_split
                            ).reset_index(drop=True)
        # arrivals lookup from CSV (robust to missing cols)
        self.p_col = "p_arrival_sample" if "p_arrival_sample" in eq.columns else None
        self.s_col = "s_arrival_sample" if "s_arrival_sample" in eq.columns else None
        # noise names (separate file if given, else same CSV's noise category)
        if cfg.stead_noise_csv:
            ndf = pd.read_csv(cfg.stead_noise_csv, low_memory=False)
            self.noise_names = ndf[ndf.trace_category == "noise"].trace_name.values
        else:
            self.noise_names = df[df.trace_category == "noise"].trace_name.values
        # choose noise mode: 'chunk' needs real noise traces; else fall back to
        # 'pre_event' = use the pre-P background of earthquake traces (works with
        # an EQ-only chunk, e.g. STEAD chunk2, no separate noise chunk needed).
        want = cfg.noise_mode
        has_chunk = len(self.noise_names) > 0
        if want == "chunk" and not has_chunk:
            print("[SteadDS] WARNING: noise_mode=chunk but no noise traces found; "
                  "falling back to pre_event.")
            self.noise_mode = "pre_event"
        elif want == "pre_event":
            self.noise_mode = "pre_event"
        elif want == "auto":
            self.noise_mode = "chunk" if has_chunk else "pre_event"
        else:
            self.noise_mode = "chunk"
        print(f"[SteadDS/{split}] noise_mode={self.noise_mode} "
              f"(noise traces available: {len(self.noise_names)})")
        self.rng = np.random.default_rng(seed_split)
        self._hs = None  # sig handle
        self._hn = None  # noise handle

    def _sig(self):
        import h5py
        if self._hs is None:
            self._hs = h5py.File(self.sig_h5, "r")
        return self._hs

    def _noi(self):
        import h5py
        if self._hn is None:
            self._hn = h5py.File(self.noi_h5, "r")
        return self._hn

    @staticmethod
    def _group(h):
        return h["data"] if "data" in h else h

    def __len__(self): return len(self.ev)

    def _load(self, handle, name):
        g = self._group(handle)[name]
        a = np.array(g, dtype=np.float32)
        if a.ndim == 2 and a.shape[0] < a.shape[1]:   # already (3,L)
            pass
        else:                                          # (L,3) -> (3,L)
            a = a.T
        a = a[[2, 1, 0], :]                            # E,N,Z -> Z,N,E
        a = a - a.mean(axis=1, keepdims=True)          # demean
        L = self.cfg.trace_len
        a = a[:, :L] if a.shape[1] >= L else np.pad(a, ((0, 0), (0, L - a.shape[1])))
        return a

    def _pre_event_noise(self):
        """Build (3, trace_len) of REAL background noise from the pre-P windows
        of random earthquake traces (self-contained; needs no noise chunk)."""
        target = self.cfg.trace_len
        segs, total, tries = [], 0, 0
        while total < target and tries < 16:
            tries += 1
            r = self.ev.iloc[int(self.rng.integers(0, len(self.ev)))]
            a = self._load(self._sig(), r.trace_name)     # (3, target)
            end = target // 4
            if self.p_col is not None:
                try:
                    p = int(float(r[self.p_col]))
                    if p > 200:
                        end = min(p - 50, target)
                except Exception:
                    pass
            end = int(max(50, min(end, target)))
            segs.append(a[:, :end]); total += end
        noise = np.concatenate(segs, axis=1)[:, :target]
        if noise.shape[1] < target:
            noise = np.pad(noise, ((0, 0), (0, target - noise.shape[1])))
        return noise.astype(np.float32)

    def __getitem__(self, i):
        row = self.ev.iloc[i]
        clean_raw = self._load(self._sig(), row.trace_name)

        def draw_noise():
            if self.noise_mode == "chunk":
                nm = self.noise_names[self.rng.integers(0, len(self.noise_names))]
                nr = self._load(self._noi(), nm)
            else:
                nr = self._pre_event_noise()
            nr = nr / (np.abs(nr).max() + 1e-8)
            snr = 10 ** (self.rng.uniform(-2, 6) / 10)   # mixing SNR -2..6 dB
            return (nr / math.sqrt(snr)).astype(np.float32)

        clean_raw = clean_raw / (np.abs(clean_raw).max() + 1e-8)
        # two INDEPENDENT real-noise draws -> Noise2Noise pair, same clean
        clean, noisy = preprocess_and_mix(clean_raw, draw_noise(), self.cfg)
        _, noisy2 = preprocess_and_mix(clean_raw, draw_noise(), self.cfg)
        phase = np.zeros(self.cfg.trace_len, np.float32)
        # P: short window; S: wider (S coda is longer), so its SNR isn't
        # under-counted by a P-sized window.
        for col, val, pre, post in ((self.p_col, 1.0, 50, 120),
                                    (self.s_col, 2.0, 30, 300)):
            if col is None:
                continue
            try:
                k = int(float(row[col]))
                if 0 <= k < self.cfg.trace_len:
                    phase[max(0, k - pre):min(self.cfg.trace_len, k + post)] = val
            except Exception:
                pass
        return (torch.from_numpy(noisy.astype(np.float32)),
                torch.from_numpy(clean.astype(np.float32)),
                torch.from_numpy(phase),
                torch.from_numpy(noisy2.astype(np.float32)))


# --------------------------------------------------------------------------- #
# Blind T-F grid mask                                                          #
# --------------------------------------------------------------------------- #
def grid_mask(Fr, T, gf, gt, of, ot, device):
    fi = torch.arange(Fr, device=device).view(Fr, 1)
    ti = torch.arange(T, device=device).view(1, T)
    m = ((fi % gf == of) & (ti % gt == ot)).float()
    return m.view(1, 1, Fr, T)


def dilate(mask, r):
    """Dilate a (1,1,F,T) binary mask by radius r (square structuring element)."""
    if r <= 0:
        return mask
    return F.max_pool2d(mask, kernel_size=2 * r + 1, stride=1, padding=r)


# --------------------------------------------------------------------------- #
# Model : Residual U-Net 2D                                                    #
# --------------------------------------------------------------------------- #
class ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.n1 = nn.GroupNorm(math.gcd(8, cin) or 1, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n2 = nn.GroupNorm(math.gcd(8, cout) or 1, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class AxialAttn(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm = nn.GroupNorm(math.gcd(8, ch) or 1, ch)
        self.q = nn.Conv2d(ch, ch, 1); self.k = nn.Conv2d(ch, ch, 1)
        self.v = nn.Conv2d(ch, ch, 1); self.o = nn.Conv2d(ch, ch, 1)

    def _ax(self, x, axis):
        B, Ch, H, W = x.shape
        q, k, v = self.q(x), self.k(x), self.v(x)
        if axis == "w":
            q, k, v = (t.permute(0, 2, 1, 3).reshape(B * H, Ch, W) for t in (q, k, v))
        else:
            q, k, v = (t.permute(0, 3, 1, 2).reshape(B * W, Ch, H) for t in (q, k, v))
        a = torch.softmax(q.transpose(1, 2) @ k / math.sqrt(Ch), -1)
        out = v @ a.transpose(1, 2)
        if axis == "w":
            return out.reshape(B, H, Ch, W).permute(0, 2, 1, 3)
        return out.reshape(B, W, Ch, H).permute(0, 2, 3, 1)

    def forward(self, x):
        h = self.norm(x)
        return x + self.o(self._ax(h, "h") + self._ax(h, "w"))


class ResUNet2D(nn.Module):
    def __init__(self, in_ch, out_ch, base=48, depth=4, attn=True, out_act=None):
        super().__init__()
        self.depth, self.out_act = depth, out_act
        chs = [base * (2 ** i) for i in range(depth + 1)]
        self.stem = nn.Conv2d(in_ch, base, 3, padding=1)
        self.downs = nn.ModuleList(); self.pools = nn.ModuleList()
        for i in range(depth):
            self.downs.append(ResBlock(chs[i], chs[i]))
            self.pools.append(nn.Conv2d(chs[i], chs[i + 1], 2, stride=2))
        self.mid = ResBlock(chs[-1], chs[-1])
        self.attn = AxialAttn(chs[-1]) if attn else nn.Identity()
        self.ups = nn.ModuleList(); self.upb = nn.ModuleList()
        for i in reversed(range(depth)):
            self.ups.append(nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2))
            self.upb.append(ResBlock(chs[i] * 2, chs[i]))
        self.head = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        _, _, H, W = x.shape
        m = 2 ** self.depth
        ph, pw = (m - H % m) % m, (m - W % m) % m
        x = F.pad(x, (0, pw, 0, ph))
        h = self.stem(x); skips = []
        for blk, pool in zip(self.downs, self.pools):
            h = blk(h); skips.append(h); h = pool(h)
        h = self.attn(self.mid(h))
        for up, blk, s in zip(self.ups, self.upb, reversed(skips)):
            h = up(h); h = blk(torch.cat([h, s], 1))
        out = self.head(h)[:, :, :H, :W]
        if self.out_act == "sigmoid":
            out = torch.sigmoid(out)
        return out


# --------------------------------------------------------------------------- #
# SNR metrics                                                                  #
# --------------------------------------------------------------------------- #
def snr_np(clean, est):
    return 10 * np.log10((clean ** 2).sum() / (((est - clean) ** 2).sum() + 1e-10) + 1e-10)


def snr_masked(clean, est, mask):
    if mask.sum() < 20:
        return None
    c, e = clean[mask], est[mask]
    return 10 * np.log10((c ** 2).sum() / (((e - c) ** 2).sum() + 1e-10) + 1e-10)


def timing_lag_ms(clean, est, mask, fs, max_lag=60):
    """
    Utah-FORGE-style timing-bias diagnostic. Cross-correlate the denoised and
    clean waveforms inside a phase window; return the lag (ms) of peak
    correlation, summed over 3 components. A well-behaved denoiser -> ~0 ms; a
    systematic offset (the 138 ms FORGE failure) shows up here.
    """
    idx = np.where(mask)[0] if mask.dtype == bool else np.where(mask > 0)[0]
    if idx.size < 40:
        return None
    lo, hi = idx.min(), idx.max() + 1
    eff = int(min(max_lag, (hi - lo) - 1))       # clamp lag to window length
    if eff < 2:
        return None
    num = np.zeros(2 * eff + 1)
    for c in range(clean.shape[0]):
        a = clean[c, lo:hi] - clean[c, lo:hi].mean()
        b = est[c, lo:hi] - est[c, lo:hi].mean()
        if a.std() < 1e-6 or b.std() < 1e-6:
            continue
        cc = ss.correlate(b, a, mode="full")
        mid = len(a) - 1
        num += cc[mid - eff: mid + eff + 1]
    if not np.any(num):
        return None
    lag = np.argmax(num) - eff                    # samples (est vs clean)
    return float(lag / fs * 1000.0)               # ms


# --------------------------------------------------------------------------- #
# Inference (j-invariant tiled reconstruction, self-supervised model)          #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def denoise_selfsup(model, noisy, cfg, win, device):
    """
    noisy (B,3,L) -> denoised (B,3,L).

    v3 'polar' inference: reconstruct each component from the OTHER two only
    (3 passes) -- this is the polarization denoiser and matches the primary
    training task. 'tf' inference: legacy j-invariant grid reconstruction.
    """
    model.eval()
    X = stft3c(noisy.to(device), cfg.n_fft, cfg.hop, win)
    Fr, T = X.shape[-2], X.shape[-1]
    mode = getattr(cfg, "ssl_mode", "n2n")
    if mode == "n2n":
        out = model(X)                          # single forward; direct denoise
    elif mode == "polar":
        out = torch.zeros_like(X)
        for k in range(3):
            inp = X.clone()
            inp[:, 2 * k:2 * k + 2] = 0.0
            pred = model(inp)
            out[:, 2 * k:2 * k + 2] = pred[:, 2 * k:2 * k + 2]
    else:
        out = torch.zeros_like(X)
        for of in range(cfg.grid_f):
            for ot in range(cfg.grid_t):
                m = grid_mask(Fr, T, cfg.grid_f, cfg.grid_t, of, ot, device)
                d = dilate(m, cfg.donut_radius)
                m6, d6 = m.expand_as(X), d.expand_as(X)
                pred = model(X * (1 - d6))
                out += pred * m6
    return istft3c(out, cfg.n_fft, cfg.hop, win, noisy.shape[-1]).cpu()


@torch.no_grad()
def denoise_supervised(model, noisy, cfg, win, device):
    model.eval()
    X = stft3c(noisy.to(device), cfg.n_fft, cfg.hop, win)   # (B,6,F,T)
    mask3 = model(X)                                          # (B,3,F,T) in [0,1]
    mask6 = mask3.repeat_interleave(2, dim=1)                 # broadcast re/im
    return istft3c(X * mask6, cfg.n_fft, cfg.hop, win, noisy.shape[-1]).cpu()


# --------------------------------------------------------------------------- #
# Training                                                                     #
# --------------------------------------------------------------------------- #
def build_ds(cfg):
    if cfg.data == "synthetic":
        return (SyntheticDS(cfg.n_train, cfg, cfg.seed),
                SyntheticDS(cfg.n_val, cfg, cfg.seed + 7))
    return (SteadDS(cfg, "train", cfg.seed), SteadDS(cfg, "val", cfg.seed + 7))


def val_snr_gain(model, dl, cfg, win, device, mode, max_batches=8):
    gains = []
    for bi, (noisy, clean, _, _) in enumerate(dl):
        if bi >= max_batches:
            break
        den = (denoise_selfsup if mode == "selfsup" else denoise_supervised)(
            model, noisy, cfg, win, device)
        for b in range(noisy.shape[0]):
            cl = clean[b].numpy()
            gains.append(snr_np(cl, den[b].numpy()) - snr_np(cl, noisy[b].numpy()))
    return float(np.mean(gains)) if gains else 0.0


def train_one(cfg, mode, tag):
    """mode: 'selfsup' (label-free) | 'supervised' (DeepDenoiser-style)."""
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    win = make_window(cfg.n_fft, device)
    train_ds, val_ds = build_ds(cfg)
    tr = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                    num_workers=cfg.num_workers, drop_last=True)
    vl = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                    num_workers=cfg.num_workers)

    if mode == "selfsup":
        model = ResUNet2D(6, 6, cfg.base_ch, cfg.depth, cfg.attn_bottleneck).to(device)
    else:
        model = ResUNet2D(6, 3, cfg.base_ch, cfg.depth, cfg.attn_bottleneck,
                          out_act="sigmoid").to(device)
    npar = sum(p.numel() for p in model.parameters())
    print(f"[HELIOS-N/{mode}] params={npar/1e6:.2f}M device={device}")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay)
    steps = cfg.epochs * max(1, len(tr)); warm = int(cfg.warmup_frac * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / max(1, warm) if s < warm else
        0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    hist = {"train": [], "val_gain": [], "epoch": []}
    best = -1e9
    best_path = MODEL_DIR / f"{tag}_best.pt"
    for ep in range(cfg.epochs):
        t_ep = time.time()
        model.train(); run = 0.0
        for noisy, clean, _, noisy2 in tr:
            noisy = noisy.to(device); clean = clean.to(device)
            X = stft3c(noisy, cfg.n_fft, cfg.hop, win)
            with torch.amp.autocast("cuda", enabled=use_amp):
                if mode == "selfsup":
                    Fr, T = X.shape[-2], X.shape[-1]
                    if cfg.ssl_mode == "n2n":
                        # NOISE2NOISE: predict a SECOND independent noisy version
                        # of the same event. Target noise is zero-mean & indep.,
                        # so the optimum is the clean signal -- NO clean labels.
                        Xb = stft3c(noisy2.to(device), cfg.n_fft, cfg.hop, win)
                        pred = model(X)
                        loss = F.mse_loss(pred, Xb)   # fp32 + grad-clip keep it stable
                    elif cfg.ssl_mode == "polar" and torch.rand(1).item() < cfg.p_polar:
                        # POLARIZATION task: mask ONE whole component; reconstruct
                        # it from the other two only. Overlap-leak-proof because
                        # the masked component contributes no input at all.
                        k = int(torch.randint(0, 3, (1,)))
                        inp = X.clone()
                        inp[:, 2 * k:2 * k + 2] = 0.0
                        pred = model(inp)
                        tgt = slice(2 * k, 2 * k + 2)
                        loss = F.mse_loss(pred[:, tgt], X[:, tgt])
                    else:
                        # DONUT T-F task: blind a grid of bins AND a ring around
                        # them (radius donut_radius), so STFT-overlap-correlated
                        # neighbours cannot leak the noise. Loss on the centres.
                        of = int(torch.randint(0, cfg.grid_f, (1,)))
                        ot = int(torch.randint(0, cfg.grid_t, (1,)))
                        m = grid_mask(Fr, T, cfg.grid_f, cfg.grid_t, of, ot, device)
                        d = dilate(m, cfg.donut_radius)          # ring+centre
                        m6, d6 = m.expand_as(X), d.expand_as(X)
                        pred = model(X * (1 - d6))               # zero centre+ring
                        loss = ((pred - X) ** 2 * m6).sum() / (m6.sum() + 1e-8)
                else:
                    mask3 = model(X)
                    mask6 = mask3.repeat_interleave(2, dim=1)
                    den = istft3c(X * mask6, cfg.n_fft, cfg.hop, win, noisy.shape[-1])
                    loss = F.l1_loss(den, clean)
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)   # skip poisoning batch
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt); scaler.update(); sched.step()
            run += loss.item()
        tr_loss = run / max(1, len(tr))
        do_val = ((ep + 1) % cfg.val_every == 0) or (ep == cfg.epochs - 1)
        if do_val:
            gain = val_snr_gain(model, vl, cfg, win, device, mode)
            hist["train"].append(tr_loss); hist["val_gain"].append(gain)
            hist["epoch"].append(ep + 1)
            improved = gain > best
            if improved:
                best = gain
                torch.save({"model": model.state_dict(), "cfg": asdict(cfg),
                            "mode": mode, "epoch": ep, "val_gain": best}, best_path)
            print(f"  [{mode}] ep {ep+1:3d}/{cfg.epochs} | loss {tr_loss:.4f} "
                  f"| val SNR gain {gain:+.3f} dB{'  *best' if improved else ''} "
                  f"| {time.time()-t_ep:.1f}s/ep")
        else:
            print(f"  [{mode}] ep {ep+1:3d}/{cfg.epochs} | loss {tr_loss:.4f} "
                  f"| (val skipped) | {time.time()-t_ep:.1f}s/ep")
    ck = torch.load(best_path, map_location=device)
    model.load_state_dict(ck["model"])
    return model, hist, best, npar, val_ds, win, device


# --------------------------------------------------------------------------- #
# Figures                                                                      #
# --------------------------------------------------------------------------- #
def fig_example_3c(cfg, model, ds, win, device):
    noisy, clean, _, _ = ds[0]
    den = denoise_selfsup(model, noisy[None], cfg, win, device)[0].numpy()
    nz, cl = noisy.numpy(), clean.numpy()
    t = np.arange(cfg.trace_len) / cfg.fs
    fig, axs = plt.subplots(3, 1, figsize=(9, 6.2), facecolor=WHITE, sharex=True)
    for c in range(3):
        axs[c].plot(t, nz[c], color="#C7CDD4", lw=0.7, label="noisy")
        axs[c].plot(t, cl[c], color="#16202E", lw=1.0, ls="--", label="clean")
        axs[c].plot(t, den[c], color="#B5377A", lw=1.0, label="HELIOS-N")
        axs[c].set_ylabel(f"{COMP_NAMES[c]}  (norm.)", fontsize=9)
        axs[c].tick_params(labelsize=8)
    axs[-1].set_xlabel("Time (s)", fontsize=10)
    axs[0].set_title("HELIOS-N  -  self-supervised 3C geophone denoising (THEIA L0)",
                     fontsize=11)
    axs[0].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9,
                  frameon=False)
    fig.tight_layout(rect=[0, 0, 0.86, 1])
    out = PDF_DIR / f"03_helios_n_example_3c_{cfg.ssl_mode}.pdf"
    fig.savefig(out, facecolor=WHITE); plt.close(fig); return out


def fig_spectrograms(cfg, model, ds, win, device):
    noisy, clean, _, _ = ds[0]
    den = denoise_selfsup(model, noisy[None], cfg, win, device)[0].numpy()
    def spec(w):
        S = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(
            w, cfg.n_fft)[::cfg.hop] * np.hanning(cfg.n_fft), axis=1)).T
        return 20 * np.log10(S + 1e-6)
    comp = 0
    mats = [spec(noisy[comp].numpy()), spec(den[comp]), spec(clean[comp].numpy())]
    titles = ["Noisy", "HELIOS-N denoised", "Clean (ground truth)"]
    vmax = np.percentile(mats[0], 99); vmin = vmax - 60
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), facecolor=WHITE)
    im = None
    for a, m, tl in zip(axs, mats, titles):
        im = a.imshow(m, aspect="auto", origin="lower", cmap="magma",
                      vmin=vmin, vmax=vmax)
        a.set_title(f"{tl}  (comp {COMP_NAMES[comp]})", fontsize=10)
        a.set_xlabel("Time frame", fontsize=8); a.set_ylabel("Freq bin", fontsize=8)
        a.tick_params(labelsize=7)
    cax = fig.add_axes([0.92, 0.18, 0.015, 0.64])
    fig.colorbar(im, cax=cax).set_label("dB", fontsize=8)
    fig.suptitle("HELIOS-N spectrogram comparison", fontsize=11)
    fig.subplots_adjust(left=0.06, right=0.9, top=0.86, bottom=0.15, wspace=0.28)
    out = PDF_DIR / f"03_helios_n_spectrograms_{cfg.ssl_mode}.pdf"
    fig.savefig(out, facecolor=WHITE); plt.close(fig); return out


def fig_hodogram(cfg, model, ds, win, device):
    """Particle motion in the N-E plane: polarization restored by denoising."""
    noisy, clean, phase, _ = ds[0]
    den = denoise_selfsup(model, noisy[None], cfg, win, device)[0].numpy()
    ph = phase.numpy()
    sel = ph == 1.0
    if sel.sum() < 20:
        sel = slice(0, cfg.trace_len)
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.6), facecolor=WHITE)
    data = [(noisy.numpy(), "Noisy", "#9AA3AE"),
            (den, "HELIOS-N", "#B5377A"),
            (clean.numpy(), "Clean", "#16202E")]
    for a, (w, tl, col) in zip(axs, data):
        a.plot(w[2][sel], w[1][sel], color=col, lw=1.0)   # E vs N
        a.set_title(tl, fontsize=10)
        a.set_xlabel("E (norm.)", fontsize=8); a.set_ylabel("N (norm.)", fontsize=8)
        a.set_aspect("equal", "box"); a.tick_params(labelsize=7)
    fig.suptitle("HELIOS-N particle motion in the P window  (polarization recovery)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = PDF_DIR / f"03_helios_n_hodogram_{cfg.ssl_mode}.pdf"
    fig.savefig(out, facecolor=WHITE); plt.close(fig); return out


def fig_snr_gain(cfg, m_self, m_sup, ds, win, device, n=64,
                 min_input_snr_db=-15.0):
    """
    Robust SNR-gain evaluation. Records whose clean signal is below a noise
    floor (input SNR < min_input_snr_db, i.e. essentially pure noise) are
    EXCLUDED -- gain is undefined when there is no signal to recover, and such
    records were the source of the huge variance. We report median + IQR
    (outlier-robust) alongside a winsorized mean.
    """
    a_all, a_p, a_s, b_all = [], [], [], []
    n_eval = n_excl = 0
    for i in range(min(n, len(ds))):
        noisy, clean, phase, _ = ds[i]
        cl = clean.numpy(); nz = noisy.numpy(); ph = phase.numpy()
        # input SNR = ||clean||^2 / ||noise||^2 ; skip near-pure-noise records
        in_snr = snr_np(cl, nz)
        if not np.isfinite(in_snr) or in_snr < min_input_snr_db:
            n_excl += 1
            continue
        n_eval += 1
        base = in_snr
        if m_self is not None:
            ds_self = denoise_selfsup(m_self, noisy[None], cfg, win, device)[0].numpy()
            a_all.append(snr_np(cl, ds_self) - base)
            for tag, store in ((1.0, a_p), (2.0, a_s)):
                mk3 = np.stack([ph == tag] * 3)
                s_b = snr_masked(cl, nz, mk3); s_d = snr_masked(cl, ds_self, mk3)
                if s_b is not None and s_d is not None:
                    store.append(s_d - s_b)
        if m_sup is not None:
            ds_sup = denoise_supervised(m_sup, noisy[None], cfg, win, device)[0].numpy()
            b_all.append(snr_np(cl, ds_sup) - base)

    def stats(v):
        if not v:
            return dict(mean=None, median=None, q25=None, q75=None, std=None)
        a = np.array(v, float)
        wins = np.clip(a, -30, 40)                   # winsorize mean/std
        return dict(mean=float(wins.mean()), median=float(np.median(a)),
                    q25=float(np.percentile(a, 25)), q75=float(np.percentile(a, 75)),
                    std=float(wins.std()))
    S_self, S_sup = stats(a_all), stats(b_all)

    fig, ax = plt.subplots(figsize=(8.4, 4.6), facecolor=WHITE)
    clipped = [np.clip(v, -30, 40) for v in (b_all + a_all)] or [0.0]
    bins = np.linspace(min(clipped) - 0.5, max(clipped) + 0.5, 30)
    if b_all:
        ax.hist(np.clip(b_all, -30, 40), bins=bins, color="#9AA3AE", alpha=0.7,
                label=f"supervised (median {S_sup['median']:+.1f} dB)")
    if a_all:
        ax.hist(np.clip(a_all, -30, 40), bins=bins, color="#3B4CC0", alpha=0.7,
                label=f"HELIOS-N N2N (median {S_self['median']:+.1f} dB)")
        ax.axvspan(S_self["q25"], S_self["q75"], color="#3B4CC0", alpha=0.12,
                   label="N2N IQR")
        ax.axvline(S_self["median"], color="#3B4CC0", lw=2)
    ax.set_xlabel("SNR gain (dB, winsorized)", fontsize=10)
    ax.set_ylabel("Count (records)", fontsize=10)
    ax.set_title(f"HELIOS-N N2N vs supervised  (n={n_eval}, {n_excl} pure-noise excl.)",
                 fontsize=11)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9,
              frameon=False)
    fig.tight_layout(rect=[0, 0, 0.74, 1])
    out = PDF_DIR / f"03_helios_n_snr_gain_{cfg.ssl_mode}.pdf"
    # bbox_inches="tight" so the centred title and margin legend are never clipped
    fig.savefig(out, facecolor=WHITE, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    summ = {
        "n_eval": n_eval, "n_excluded_purenoise": n_excl,
        "selfsup_gain_mean_db": S_self["mean"],
        "selfsup_gain_median_db": S_self["median"],
        "selfsup_gain_iqr_db": ([S_self["q25"], S_self["q75"]]
                                if S_self["q25"] is not None else None),
        "selfsup_gain_std_db": S_self["std"],
        "supervised_gain_mean_db": S_sup["mean"],
        "supervised_gain_median_db": S_sup["median"],
        "selfsup_gain_P_median_db": float(np.median(a_p)) if a_p else None,
        "selfsup_gain_S_median_db": float(np.median(a_s)) if a_s else None,
    }
    return out, summ


def fig_timing_bias(cfg, m_self, m_sup, ds, win, device, n=64):
    """
    The Utah-FORGE diagnostic: does denoising SHIFT arrival timing? Compares
    bandpass-only (zero by construction), HELIOS-N self-sup, and the supervised
    baseline, for P and S windows. Near-zero bias => safe to feed downstream.
    """
    names = ["bandpass-only"]
    if m_self is not None:
        names.append("HELIOS-N self-sup")
    if m_sup is not None:
        names.append("supervised")
    biasP = {k: [] for k in names}; biasS = {k: [] for k in names}
    for i in range(min(n, len(ds))):
        noisy, clean, phase, _ = ds[i]
        cl = clean.numpy(); nz = noisy.numpy(); ph = phase.numpy()
        outs = {"bandpass-only": bandpass_only(nz, cfg)}
        if m_self is not None:
            outs["HELIOS-N self-sup"] = denoise_selfsup(
                m_self, noisy[None], cfg, win, device)[0].numpy()
        if m_sup is not None:
            outs["supervised"] = denoise_supervised(
                m_sup, noisy[None], cfg, win, device)[0].numpy()
        for name, est in outs.items():
            lp = timing_lag_ms(cl, est, ph == 1, cfg.fs)
            lsx = timing_lag_ms(cl, est, ph == 2, cfg.fs)
            if lp is not None:
                biasP[name].append(lp)
            if lsx is not None:
                biasS[name].append(lsx)

    x = np.arange(len(names)); w = 0.36
    mP = [np.mean(biasP[k]) if biasP[k] else 0 for k in names]
    sP = [np.std(biasP[k]) if biasP[k] else 0 for k in names]
    mS = [np.mean(biasS[k]) if biasS[k] else 0 for k in names]
    sS = [np.std(biasS[k]) if biasS[k] else 0 for k in names]
    fig, ax = plt.subplots(figsize=(8.4, 4.6), facecolor=WHITE)
    ax.bar(x - w / 2, mP, w, yerr=sP, capsize=3, color="#3B4CC0", label="P window")
    ax.bar(x + w / 2, mS, w, yerr=sS, capsize=3, color="#B5377A", label="S window")
    ax.axhline(0, color="#16202E", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("Arrival timing bias (ms)", fontsize=10)
    ax.set_title("HELIOS-N timing-bias diagnostic  (Utah-FORGE failure mode)",
                 fontsize=11)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9,
              frameon=False)
    fig.tight_layout(rect=[0, 0, 0.80, 1])
    out = PDF_DIR / f"03_helios_n_timing_bias_{cfg.ssl_mode}.pdf"
    fig.savefig(out, facecolor=WHITE); plt.close(fig)
    summ = {f"timing_bias_ms__{k}": {
        "P_mean": float(np.mean(biasP[k])) if biasP[k] else None,
        "P_abs_mean": float(np.mean(np.abs(biasP[k]))) if biasP[k] else None,
        "S_mean": float(np.mean(biasS[k])) if biasS[k] else None,
        "S_abs_mean": float(np.mean(np.abs(biasS[k]))) if biasS[k] else None,
    } for k in names}
    return out, summ


def fig_curves(cfg, h_self, h_sup):
    fig, ax = plt.subplots(figsize=(7.4, 4.4), facecolor=WHITE)
    if h_self is not None:
        ep_s = h_self.get("epoch") or list(range(1, len(h_self["val_gain"]) + 1))
        ax.plot(ep_s, h_self["val_gain"], color="#3B4CC0", lw=2, marker="o",
                ms=3, label="HELIOS-N self-sup")
    if h_sup is not None:
        ep_b = h_sup.get("epoch") or list(range(1, len(h_sup["val_gain"]) + 1))
        ax.plot(ep_b, h_sup["val_gain"], color="#9AA3AE", lw=2, marker="s",
                ms=3, label="supervised baseline")
    ax.set_xlabel("Epoch", fontsize=10); ax.set_ylabel("Val SNR gain (dB)", fontsize=10)
    ax.set_title("HELIOS-N training: val SNR gain", fontsize=11)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=2,
                  fontsize=9, frameon=False)
    else:
        ax.text(0.5, 0.5, "training history not available (eval_only)",
                ha="center", va="center", fontsize=10, color="#5B6470",
                transform=ax.transAxes)
    fig.tight_layout(rect=[0, 0.10, 1, 1])
    out = PDF_DIR / f"03_helios_n_training_curves_{cfg.ssl_mode}.pdf"
    fig.savefig(out, facecolor=WHITE); plt.close(fig); return out


# --------------------------------------------------------------------------- #
# Data validation (dry-run) : confirm the loader on REAL files before training  #
# --------------------------------------------------------------------------- #
def validate_data(cfg, k=6):
    """
    Load a handful of records, print structure/stats, run ONE forward through
    the self-sup and supervised pipelines (untrained) to confirm the STFT/mask/
    ISTFT plumbing and shapes, and save a QC figure. No training.
    """
    import pandas as pd
    device = torch.device(cfg.device)
    win = make_window(cfg.n_fft, device)
    print(f"=== HELIOS-N data validation : data={cfg.data} ===")

    if cfg.data == "stead":
        df = pd.read_csv(cfg.stead_csv, low_memory=False)
        print("CSV rows:", len(df))
        if "trace_category" in df.columns:
            print("categories:", df.trace_category.value_counts().to_dict())
        for c in ("trace_name", "p_arrival_sample", "s_arrival_sample"):
            print(f"  column '{c}':", "present" if c in df.columns else "MISSING")

    ds = (SyntheticDS(k, cfg, cfg.seed) if cfg.data == "synthetic"
          else SteadDS(cfg, "val", cfg.seed))
    k = min(k, len(ds))
    print(f"dataset len={len(ds)}  inspecting {k} records")

    snrs, hasP, hasS = [], 0, 0
    fig, axs = plt.subplots(k, 1, figsize=(9, 1.5 * k), facecolor=WHITE, sharex=True)
    axs = np.atleast_1d(axs)
    t = np.arange(cfg.trace_len) / cfg.fs
    for i in range(k):
        noisy, clean, phase, _ = ds[i]
        nz, cl, ph = noisy.numpy(), clean.numpy(), phase.numpy()
        snr = snr_np(cl, nz)
        snrs.append(snr)
        hasP += int((ph == 1).any()); hasS += int((ph == 2).any())
        print(f"  rec {i}: noisy{tuple(nz.shape)} clean{tuple(cl.shape)} "
              f"input-SNR={snr:+.2f}dB  P={'Y' if (ph==1).any() else '-'} "
              f"S={'Y' if (ph==2).any() else '-'}  "
              f"RMS(Z,N,E)={np.sqrt((cl**2).mean(1)).round(2)}")
        axs[i].plot(t, nz[0], color="#C7CDD4", lw=0.6, label="noisy Z")
        axs[i].plot(t, cl[0], color="#16202E", lw=0.9, label="clean Z")
        axs[i].set_ylabel(f"rec {i}", fontsize=8); axs[i].tick_params(labelsize=7)
    axs[0].set_title("HELIOS-N data validation : Z component (noisy vs clean)",
                     fontsize=11)
    axs[0].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8,
                  frameon=False)
    axs[-1].set_xlabel("Time (s)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 0.85, 1])
    out = PDF_DIR / "03_helios_n_data_validation.pdf"
    fig.savefig(out, facecolor=WHITE); plt.close(fig)

    # one forward through both pipelines (untrained) to confirm plumbing
    noisy, _, _, _ = ds[0]
    m_self = ResUNet2D(6, 6, 16, 2, False).to(device)
    m_sup = ResUNet2D(6, 3, 16, 2, False, out_act="sigmoid").to(device)
    d1 = denoise_selfsup(m_self, noisy[None], cfg, win, device)
    d2 = denoise_supervised(m_sup, noisy[None], cfg, win, device)
    print(f"forward OK: selfsup out {tuple(d1.shape)} | supervised out {tuple(d2.shape)}")
    print(f"mean input-SNR over {k} recs = {np.mean(snrs):+.2f} dB | "
          f"P present {hasP}/{k}, S present {hasS}/{k}")
    print(f"[validation] QC figure -> {out}")
    print("[validation] loader OK. Ready for the paper run.")


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="HELIOS-N self-supervised 3C geophone denoiser (THEIA L0)")
    ap.add_argument("--preset", choices=["smoke", "paper"], default="paper")
    ap.add_argument("--data", choices=["synthetic", "stead"], default="synthetic")
    ap.add_argument("--stead_hdf5", default="")
    ap.add_argument("--stead_csv", default="")
    ap.add_argument("--stead_noise_hdf5", default="")
    ap.add_argument("--stead_noise_csv", default="")
    ap.add_argument("--noise_mode", choices=["auto", "chunk", "pre_event"],
                    default="auto",
                    help="pre_event = use pre-P background (works with EQ-only chunk)")
    ap.add_argument("--ssl_mode", choices=["n2n", "polar", "tf"], default="n2n",
                    help="n2n = Noise2Noise (v3, recommended) ; polar/tf = ablations")
    ap.add_argument("--p_polar", type=float, default=None)
    ap.add_argument("--donut_radius", type=int, default=None)
    ap.add_argument("--only", choices=["both", "selfsup", "supervised"],
                    default="both", help="train only one branch (faster iteration)")
    ap.add_argument("--validate", action="store_true",
                    help="dry-run: check loader + plumbing, no training")
    ap.add_argument("--eval_only", action="store_true",
                    help="load best checkpoints and regenerate figures/metrics only")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"],
                    default="auto", help="auto = cuda>mps>cpu")
    ap.add_argument("--val_every", type=int, default=None,
                    help="run the costly j-invariant validation every N epochs")
    ap.add_argument("--n_train", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--base_ch", type=int, default=None)
    ap.add_argument("--num_workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    cfg = Config(data=args.data, stead_hdf5=args.stead_hdf5,
                 stead_csv=args.stead_csv, stead_noise_hdf5=args.stead_noise_hdf5,
                 stead_noise_csv=args.stead_noise_csv, noise_mode=args.noise_mode,
                 ssl_mode=args.ssl_mode, seed=args.seed)
    if args.preset == "smoke":
        cfg = smoke(cfg)
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.device != "auto":
        cfg.device = args.device
    for k in ("val_every", "n_train", "batch_size", "base_ch", "num_workers"):
        v = getattr(args, k)
        if v is not None:
            setattr(cfg, k, v)
    if args.p_polar is not None:
        cfg.p_polar = args.p_polar
    if args.donut_radius is not None:
        cfg.donut_radius = args.donut_radius

    # CPU: use all cores for the tensor math (helps when no GPU is present)
    if cfg.device == "cpu":
        try:
            import os
            torch.set_num_threads(max(1, os.cpu_count() or 1))
        except Exception:
            pass
    hint = {"cuda": "fast", "mps": "Apple GPU (set PYTORCH_ENABLE_MPS_FALLBACK=1)",
            "cpu": "SLOW - prefer --device mps on Mac, or a CUDA/Colab GPU"}
    print(f"[HELIOS-N] device={cfg.device}  ({hint.get(cfg.device, '')})  "
          f"n_train={cfg.n_train} batch={cfg.batch_size} base_ch={cfg.base_ch} "
          f"epochs={cfg.epochs} val_every={cfg.val_every}")

    if args.validate:
        validate_data(cfg)
        return

    m_self = h_self = m_sup = h_sup = None
    best_self = best_sup = None
    npar = 0
    val_ds = win = device = None

    if args.eval_only:
        device = torch.device(cfg.device)
        _, val_ds = build_ds(cfg)

        def _load(path, out_ch, out_act=None):
            if not path.exists():
                return None, None
            ck = torch.load(path, map_location=device)
            c = ck.get("cfg", {})
            cfg.base_ch = c.get("base_ch", cfg.base_ch)
            cfg.depth = c.get("depth", cfg.depth)
            cfg.attn_bottleneck = c.get("attn_bottleneck", cfg.attn_bottleneck)
            m = ResUNet2D(6, out_ch, cfg.base_ch, cfg.depth, cfg.attn_bottleneck,
                          out_act=out_act).to(device)
            m.load_state_dict(ck["model"])
            return m, ck.get("val_gain")
        win = make_window(cfg.n_fft, device)
        p_self = MODEL_DIR / f"helios_n_selfsup_{cfg.ssl_mode}_best.pt"
        if not p_self.exists():
            p_self = MODEL_DIR / "helios_n_selfsup_best.pt"   # legacy name
        m_self, best_self = _load(p_self, 6)
        m_sup, best_sup = _load(MODEL_DIR / "helios_n_supervised_best.pt", 3,
                                out_act="sigmoid")
        ref = m_self or m_sup
        if ref is None:
            print("[HELIOS-N] eval_only: no checkpoints found in models/. "
                  "Train first."); return
        npar = sum(p.numel() for p in ref.parameters())
        print(f"[HELIOS-N] eval_only: loaded "
              f"{'selfsup ' if m_self else ''}{'supervised' if m_sup else ''}")
    else:
        if args.only in ("both", "selfsup"):
            print(f"=== HELIOS-N : self-supervised branch (v3 {cfg.ssl_mode}) ===")
            m_self, h_self, best_self, npar, val_ds, win, device = train_one(
                cfg, "selfsup", f"helios_n_selfsup_{cfg.ssl_mode}")
        if args.only in ("both", "supervised"):
            print("=== HELIOS-N : supervised baseline (DeepDenoiser-style) ===")
            r = train_one(cfg, "supervised", "helios_n_supervised")
            m_sup, h_sup, best_sup = r[0], r[1], r[2]
            if val_ds is None:
                npar, val_ds, win, device = r[3], r[4], r[5], r[6]

    # for comparison figures, load the other branch from disk if it exists
    if m_sup is None and (MODEL_DIR / "helios_n_supervised_best.pt").exists():
        try:
            mm = ResUNet2D(6, 3, cfg.base_ch, cfg.depth, cfg.attn_bottleneck,
                           out_act="sigmoid").to(device)
            mm.load_state_dict(torch.load(
                MODEL_DIR / "helios_n_supervised_best.pt",
                map_location=device)["model"])
            m_sup = mm
            print("[HELIOS-N] loaded existing supervised checkpoint for comparison")
        except Exception:
            pass

    figs = []
    if m_self is not None:
        figs.append(fig_example_3c(cfg, m_self, val_ds, win, device))
        figs.append(fig_spectrograms(cfg, m_self, val_ds, win, device))
        figs.append(fig_hodogram(cfg, m_self, val_ds, win, device))
    f4, summ = fig_snr_gain(cfg, m_self, m_sup, val_ds, win, device,
                            n=min(64, cfg.n_val))
    f5 = fig_curves(cfg, h_self, h_sup)
    f6, tbias = fig_timing_bias(cfg, m_self, m_sup, val_ds, win, device,
                                n=min(64, cfg.n_val))
    figs += [f4, f5, f6]

    metrics = {
        "version": "v3.1",
        "ssl_mode": cfg.ssl_mode, "p_polar": cfg.p_polar,
        "donut_radius": cfg.donut_radius, "only": args.only,
        "data": cfg.data, "preset": args.preset, "params_M": round(npar / 1e6, 3),
        "best_val_gain_selfsup_db": best_self,
        "best_val_gain_supervised_db": best_sup,
        "trace_len": cfg.trace_len, "fs": cfg.fs,
        "band_hz": [cfg.freqmin, cfg.freqmax], "taper_pct": cfg.taper_pct,
        "n_fft": cfg.n_fft, "hop": cfg.hop,
        "grid_f": cfg.grid_f, "grid_t": cfg.grid_t, "epochs": cfg.epochs,
        **summ, **tbias,
    }
    with open(DATA_DIR / "03_helios_n_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    # per-mode copy (n2n/polar/tf) so the ablation summary can read all of them
    if m_self is not None:
        with open(DATA_DIR / f"03_helios_n_metrics_{cfg.ssl_mode}.json", "w") as f:
            json.dump(metrics, f, indent=2)
    print("\n[HELIOS-N] figures:", *[str(p) for p in figs], sep="\n  ")
    print("[HELIOS-N] metrics:", json.dumps(metrics, indent=2))
    print("\n[HELIOS-N] NOTE: denoising is a DETECTION / weak-event front-end. "
          "Keep timing-critical picks on bandpass-only or bias-correct downstream "
          "(keep timing-critical picks on bandpass or bias-correct downstream).")


if __name__ == "__main__":
    main()
