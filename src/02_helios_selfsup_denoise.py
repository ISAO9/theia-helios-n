# Copyright (c) 2026 Isao Kurosawa (IVXA, Japan).
# SPDX-License-Identifier: MIT
"""
02_helios_selfsup_denoise.py
===============================================================================
HELIOS  -  THEIA L0 self-supervised coherence-core DAS denoiser  (MVP).

WHAT THIS SCRIPT DOES
---------------------
Trains a SELF-SUPERVISED, label-free denoiser for Distributed Acoustic Sensing
(DAS) that exploits spatial coherence across channels. DAS signal is spatially coherent (wavefronts move out across
channels); much DAS noise (optical / laser phase / common-mode / fading /
instrument) is spatially INCOHERENT. We use the Noise2Self / j-invariant
"blind-trace" principle (cf. van den Ende et al., jDAS, IEEE TNNLS 2021):

    A whole channel is masked from the input; the network must reconstruct it
    from its neighbours. The coherent (predictable-from-neighbours) component
    = signal is recovered; the incoherent component = noise is not, hence
    removed. The loss is computed ONLY on masked channels, against the NOISY
    data itself -> no clean ground truth is ever needed.

HELIOS-D denoises in the spatial domain and is a prototype companion to the
single-station 3C denoiser (HELIOS-N, Script 03).

HONEST PHYSICAL LIMIT
---------------------
Broadside P energy that the fibre never captured (axial-strain sensitivity,
confirmed in MOIRAI) cannot be restored by any denoiser. Synthetic events are
tagged P/S so SNR gain is reported SEPARATELY and not over-claimed.

DATA
----
  --data synthetic : self-contained generator with spatially-coherent moveout
                     events + spatially-incoherent noise + a clean ground truth
                     (used for honest SNR-gain measurement and for smoke/CI).
  --data real      : directory of .npy or .h5 files, each a 2D array
                     (channels x time). Per-window robust (MAD) normalisation;
                     a per-channel MAD equaliser stands in for the CHIRON
                     coupling-calibration hook (integration point marked below).

OUTPUTS
-------
  models/helios_best.pt , models/helios_last.pt   (best-checkpoint on val SNR
                     gain for synthetic, or val masked-loss for real)
  PDF/02_helios_example_gather.pdf                (noisy/denoised/clean/residual)
  PDF/02_helios_metrics.pdf                       (SNR-gain dist / semblance)
  PDF/02_helios_training_curves.pdf               (loss + val metric)
  PDF/02_helios_trace_overlay.pdf                 (single-channel fidelity)
  data/02_helios_metrics.json                     (all numbers)
  (all figures: white background, English labels, legends placed in the margin)

CONVENTIONS
-----------
  uv venv ; numbered scripts w/ docstring headers ; figures as PDF (white bg,
  English, margin legends) ; best-checkpoint saving to models/ ;
  honest reporting of negatives. Affiliation: IVXA, Japan.

RUN
---
  # quick end-to-end self-test (CPU-friendly):
  uv run python src/02_helios_selfsup_denoise.py --preset smoke --data synthetic

  # paper-grade run on real DAS (GPU):
  uv run python src/02_helios_selfsup_denoise.py --preset paper --data real \
        --data_dir data/das_windows --data_key data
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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "PDF"
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
for d in (PDF_DIR, DATA_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)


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
    # data
    data: str = "synthetic"            # synthetic | real
    data_dir: str = "data/das_windows"
    data_key: str = "data"             # h5 dataset key / npy is array
    n_channels: int = 96               # channels per window
    n_time: int = 1024                 # time samples per window
    n_train: int = 4096                # synthetic: #windows ; real: cap
    n_val: int = 512
    # blind-trace masking (j-invariant partition)
    blind_stride: int = 4              # J : 1 of every J channels is blind
    # model
    base_ch: int = 64
    depth: int = 4
    attn_bottleneck: bool = True
    # optim
    epochs: int = 120
    batch_size: int = 16
    lr: float = 2.0e-4
    weight_decay: float = 1.0e-4
    grad_clip: float = 1.0
    warmup_frac: float = 0.05
    # misc
    seed: int = 1234
    num_workers: int = 4
    device: str = field(default_factory=pick_device)
    amp: bool = True
    tag: str = "helios"


def smoke(cfg: Config) -> Config:
    """Tiny config for a fast end-to-end self-test on CPU."""
    cfg.n_channels, cfg.n_time = 32, 256
    cfg.n_train, cfg.n_val = 48, 12
    cfg.base_ch, cfg.depth, cfg.attn_bottleneck = 16, 2, False
    cfg.epochs, cfg.batch_size = 2, 6
    cfg.num_workers = 0
    cfg.amp = False
    return cfg


# --------------------------------------------------------------------------- #
# Reproducibility                                                              #
# --------------------------------------------------------------------------- #
def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- #
# Synthetic DAS generator (coherent moveout signal + incoherent noise + GT)    #
# --------------------------------------------------------------------------- #
def ricker(n: int, dt: float, f0: float) -> np.ndarray:
    """Zero-phase Ricker wavelet of length n."""
    t = (np.arange(n) - n // 2) * dt
    a = (np.pi * f0 * t) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def _bandlimited_noise(shape, dt, f_lo, f_hi, rng):
    """Per-channel INDEPENDENT (spatially incoherent) band-limited noise."""
    C, T = shape
    w = rng.standard_normal((C, T))
    W = np.fft.rfft(w, axis=1)
    freqs = np.fft.rfftfreq(T, dt)
    band = ((freqs >= f_lo) & (freqs <= f_hi)).astype(float)
    # soft taper of the band edges
    band = np.clip(band + 0.05, 0, 1)
    W *= band[None, :]
    out = np.fft.irfft(W, n=T, axis=1)
    out /= (out.std() + 1e-8)
    return out


def make_synthetic_gather(C: int, T: int, rng: np.random.Generator,
                          dt: float = 4e-3, target_snr_db: float = -2.0):
    """
    Return (noisy, clean, phase_mask) for one gather.

    Signal: 2-4 coherent moveout events (linear or hyperbolic), each tagged
            P (faster, weaker on DAS) or S (slower, stronger on DAS) to honour
            the DAS axial-strain physics. Amplitude tapered across channels.
    Noise : spatially INCOHERENT band-limited noise (+ a small coherent
            low-velocity component to make it non-trivial).
    """
    clean = np.zeros((C, T), dtype=np.float32)
    phase = np.zeros((C, T), dtype=np.float32)  # 1 where P, 2 where S (coarse)
    x = np.arange(C)

    n_events = rng.integers(2, 5)
    for _ in range(n_events):
        is_S = rng.random() < 0.6
        f0 = rng.uniform(8, 16) if is_S else rng.uniform(14, 26)
        wlen = int(rng.uniform(0.10, 0.18) / dt)
        wlen += wlen % 2
        wav = ricker(wlen, dt, f0).astype(np.float32)
        # DAS axial-strain bias: S stronger than broadside P
        amp0 = (rng.uniform(0.8, 1.3) if is_S else rng.uniform(0.25, 0.5))
        c0 = rng.uniform(0, C)
        t0 = rng.uniform(0.15, 0.7) * T
        if rng.random() < 0.5:                      # linear moveout
            slope = rng.uniform(-1.2, 1.2)          # samples / channel
            tt = t0 + slope * (x - c0)
        else:                                       # hyperbolic moveout
            v = rng.uniform(40, 120)                # samples-equivalent
            tt = np.sqrt(t0 ** 2 + ((x - c0) * (T / (4 * v))) ** 2)
        taper = np.exp(-((x - c0) ** 2) / (2 * (rng.uniform(C / 6, C / 2)) ** 2))
        for c in range(C):
            ti = int(round(tt[c]))
            lo = ti - wlen // 2
            if lo < 0 or lo + wlen > T:
                continue
            a = amp0 * taper[c]
            clean[c, lo:lo + wlen] += a * wav
            seg = phase[c, lo:lo + wlen]
            seg[:] = np.where(np.abs(wav) > 0.2 * np.abs(wav).max(),
                              (2.0 if is_S else 1.0), seg)

    # spatially incoherent noise + small coherent low-velocity noise
    incoh = _bandlimited_noise((C, T), dt, 2.0, 60.0, rng).astype(np.float32)
    coh = np.zeros((C, T), dtype=np.float32)
    if rng.random() < 0.5:
        base = _bandlimited_noise((1, T), dt, 1.0, 8.0, rng)[0]
        shift = rng.uniform(0.5, 2.0)
        for c in range(C):
            s = int(c * shift)
            coh[c] = np.roll(base, s)
        coh /= (coh.std() + 1e-8)

    sig_p = float(np.mean(clean ** 2)) + 1e-12
    noise = 0.85 * incoh + 0.15 * coh
    noise /= (noise.std() + 1e-8)
    target = 10 ** (target_snr_db / 10.0)
    noise_scale = math.sqrt(sig_p / target)
    noisy = clean + noise_scale * noise
    return noisy.astype(np.float32), clean.astype(np.float32), phase


# --------------------------------------------------------------------------- #
# Datasets                                                                     #
# --------------------------------------------------------------------------- #
def robust_norm(a: np.ndarray, eps: float = 1e-8):
    """Per-window robust scaling by MAD; returns (normed, scale)."""
    med = np.median(a)
    mad = np.median(np.abs(a - med)) + eps
    return ((a - med) / (1.4826 * mad)).astype(np.float32), float(1.4826 * mad)


def chiron_channel_equalise(a: np.ndarray, eps: float = 1e-8):
    """
    CHIRON hook (stand-in): equalise per-channel coupling/gain so the spatial
    stationarity assumed by the j-invariant scheme holds. Replace this with the
    calibrated CHIRON per-channel sensitivity (x14.9 gradient) in production.
    """
    g = np.median(np.abs(a), axis=1, keepdims=True) + eps
    g /= np.median(g)
    return (a / g).astype(np.float32)


class SyntheticDAS(Dataset):
    def __init__(self, n: int, C: int, T: int, seed: int):
        self.n, self.C, self.T = n, C, T
        self.rng = np.random.default_rng(seed)
        # pre-draw seeds so __getitem__ is deterministic & worker-safe
        self.seeds = self.rng.integers(0, 2 ** 31 - 1, size=n)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng(int(self.seeds[i]))
        noisy, clean, phase = make_synthetic_gather(self.C, self.T, rng)
        noisy_n, scale = robust_norm(noisy)
        clean_n = (clean / scale).astype(np.float32)
        return (torch.from_numpy(noisy_n)[None],   # (1,C,T)
                torch.from_numpy(clean_n)[None],
                torch.from_numpy(phase)[None])


class RealDAS(Dataset):
    """Directory of .npy/.h5 windows (channels x time). No ground truth."""

    def __init__(self, data_dir: str, key: str, C: int, T: int, cap: int):
        self.C, self.T, self.key = C, T, key
        p = Path(data_dir)
        self.files = sorted([*p.glob("*.npy"), *p.glob("*.h5"), *p.glob("*.hdf5")])
        if not self.files:
            raise FileNotFoundError(f"No .npy/.h5 windows found in {data_dir}")
        self.index = []  # (file_idx, c0, t0)
        for fi, f in enumerate(self.files):
            shp = self._shape(f)
            cc = max(1, shp[0] // C)
            tt = max(1, shp[1] // T)
            for ci in range(cc):
                for ti in range(tt):
                    self.index.append((fi, ci * C, ti * T))
                    if len(self.index) >= cap:
                        break
        self.index = self.index[:cap]

    def _shape(self, f):
        if f.suffix == ".npy":
            return np.load(f, mmap_mode="r").shape
        import h5py
        with h5py.File(f, "r") as h:
            return h[self.key].shape

    def _load(self, f, c0, t0):
        if f.suffix == ".npy":
            a = np.load(f, mmap_mode="r")[c0:c0 + self.C, t0:t0 + self.T]
        else:
            import h5py
            with h5py.File(f, "r") as h:
                a = h[self.key][c0:c0 + self.C, t0:t0 + self.T]
        return np.asarray(a, dtype=np.float32)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        fi, c0, t0 = self.index[i]
        a = self._load(self.files[fi], c0, t0)
        a = chiron_channel_equalise(a)
        a, _ = robust_norm(a)
        z = torch.zeros(1, self.C, self.T)  # dummy "clean"/"phase" placeholders
        return torch.from_numpy(a)[None], z, z


# --------------------------------------------------------------------------- #
# Blind-trace masking (j-invariant partition over channels)                    #
# --------------------------------------------------------------------------- #
def blind_mask(C: int, stride: int, offset: int, device) -> torch.Tensor:
    """(1,1,C,1) mask: 1 on blind channels (idx % stride == offset)."""
    idx = torch.arange(C, device=device)
    m = (idx % stride == offset).float()
    return m.view(1, 1, C, 1)


# --------------------------------------------------------------------------- #
# Model : Residual U-Net 2D (channels x time as an image)                      #
# --------------------------------------------------------------------------- #
class ResBlock(nn.Module):
    def __init__(self, cin, cout, groups=8):
        super().__init__()
        g1 = math.gcd(groups, cin) or 1
        g2 = math.gcd(groups, cout) or 1
        self.n1 = nn.GroupNorm(g1, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n2 = nn.GroupNorm(g2, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class AxialAttn(nn.Module):
    """Light attention over channels then time at the bottleneck."""

    def __init__(self, ch, heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(math.gcd(8, ch) or 1, ch)
        self.q = nn.Conv2d(ch, ch, 1)
        self.k = nn.Conv2d(ch, ch, 1)
        self.v = nn.Conv2d(ch, ch, 1)
        self.o = nn.Conv2d(ch, ch, 1)
        self.heads = heads

    def _attn(self, x, axis):
        B, Ch, H, W = x.shape
        q, k, v = self.q(x), self.k(x), self.v(x)
        if axis == "w":
            q = q.permute(0, 2, 1, 3).reshape(B * H, Ch, W)
            k = k.permute(0, 2, 1, 3).reshape(B * H, Ch, W)
            v = v.permute(0, 2, 1, 3).reshape(B * H, Ch, W)
        else:
            q = q.permute(0, 3, 1, 2).reshape(B * W, Ch, H)
            k = k.permute(0, 3, 1, 2).reshape(B * W, Ch, H)
            v = v.permute(0, 3, 1, 2).reshape(B * W, Ch, H)
        a = torch.softmax(q.transpose(1, 2) @ k / math.sqrt(Ch), dim=-1)
        out = v @ a.transpose(1, 2)
        if axis == "w":
            out = out.reshape(B, H, Ch, W).permute(0, 2, 1, 3)
        else:
            out = out.reshape(B, W, Ch, H).permute(0, 2, 3, 1)
        return out

    def forward(self, x):
        h = self.norm(x)
        h = self._attn(h, "h") + self._attn(h, "w")
        return x + self.o(h)


class ResUNet2D(nn.Module):
    def __init__(self, base=64, depth=4, in_ch=2, attn=True):
        super().__init__()
        self.depth = depth
        self.stem = nn.Conv2d(in_ch, base, 3, padding=1)
        chs = [base * (2 ** i) for i in range(depth + 1)]
        self.downs = nn.ModuleList()
        self.pools = nn.ModuleList()
        for i in range(depth):
            self.downs.append(ResBlock(chs[i], chs[i]))
            self.pools.append(nn.Conv2d(chs[i], chs[i + 1], 2, stride=2))
        self.mid = ResBlock(chs[-1], chs[-1])
        self.attn = AxialAttn(chs[-1]) if attn else nn.Identity()
        self.ups = nn.ModuleList()
        self.upblocks = nn.ModuleList()
        for i in reversed(range(depth)):
            self.ups.append(nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2))
            self.upblocks.append(ResBlock(chs[i] * 2, chs[i]))
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        # pad to multiple of 2**depth
        _, _, H, W = x.shape
        m = 2 ** self.depth
        ph, pw = (m - H % m) % m, (m - W % m) % m
        x = F.pad(x, (0, pw, 0, ph))
        h = self.stem(x)
        skips = []
        for blk, pool in zip(self.downs, self.pools):
            h = blk(h)
            skips.append(h)
            h = pool(h)
        h = self.attn(self.mid(h))
        for up, blk, s in zip(self.ups, self.upblocks, reversed(skips)):
            h = up(h)
            h = blk(torch.cat([h, s], dim=1))
        out = self.head(h)
        return out[:, :, :H, :W]


# --------------------------------------------------------------------------- #
# Metrics                                                                      #
# --------------------------------------------------------------------------- #
def snr_db(ref: torch.Tensor, est: torch.Tensor, eps=1e-10) -> torch.Tensor:
    num = (ref ** 2).sum(dim=(-1, -2))
    den = ((est - ref) ** 2).sum(dim=(-1, -2)) + eps
    return 10.0 * torch.log10(num / den + eps)


def local_semblance(gather: np.ndarray, win: int = 32) -> float:
    """Mean inter-channel semblance (coherence) over sliding time windows."""
    C, T = gather.shape
    vals = []
    for t in range(0, T - win, win):
        seg = gather[:, t:t + win]
        num = (seg.sum(axis=0)) ** 2
        den = C * (seg ** 2).sum(axis=0) + 1e-10
        vals.append(float(np.mean(num / den)))
    return float(np.mean(vals)) if vals else 0.0


# --------------------------------------------------------------------------- #
# J-invariant full-gather inference                                            #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def denoise_gather(model, noisy: torch.Tensor, stride: int, device) -> torch.Tensor:
    """noisy (1,1,C,T) -> denoised (1,1,C,T). Every channel predicted blind."""
    model.eval()
    C = noisy.shape[2]
    out = torch.zeros_like(noisy)
    for off in range(stride):
        m = blind_mask(C, stride, off, device)
        x_in = noisy * (1 - m)
        inp = torch.cat([x_in, m.expand_as(noisy)], dim=1)
        pred = model(inp.to(device)).cpu()
        out += pred * m.cpu()
    return out


# --------------------------------------------------------------------------- #
# Training                                                                     #
# --------------------------------------------------------------------------- #
def masked_mse(pred, target, mask):
    diff = (pred - target) ** 2 * mask
    return diff.sum() / (mask.sum() + 1e-8)


def train(cfg: Config):
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    print(f"[HELIOS] device={device} preset data={cfg.data} "
          f"C={cfg.n_channels} T={cfg.n_time}")

    if cfg.data == "synthetic":
        train_ds = SyntheticDAS(cfg.n_train, cfg.n_channels, cfg.n_time, cfg.seed)
        val_ds = SyntheticDAS(cfg.n_val, cfg.n_channels, cfg.n_time, cfg.seed + 7)
    else:
        full = RealDAS(cfg.data_dir, cfg.data_key, cfg.n_channels, cfg.n_time,
                       cfg.n_train + cfg.n_val)
        n_val = min(cfg.n_val, len(full) // 5)
        val_ds, train_ds = torch.utils.data.random_split(
            full, [n_val, len(full) - n_val],
            generator=torch.Generator().manual_seed(cfg.seed))

    train_dl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                          num_workers=cfg.num_workers, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                        num_workers=cfg.num_workers)

    model = ResUNet2D(cfg.base_ch, cfg.depth, in_ch=2,
                      attn=cfg.attn_bottleneck).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[HELIOS] params={n_params/1e6:.2f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay)
    steps = cfg.epochs * max(1, len(train_dl))
    warm = int(cfg.warmup_frac * steps)

    def lr_at(s):
        if s < warm:
            return s / max(1, warm)
        p = (s - warm) / max(1, steps - warm)
        return 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    hist = {"train_loss": [], "val_loss": [], "val_metric": []}
    best = -1e9
    best_path = MODEL_DIR / f"{cfg.tag}_best.pt"
    last_path = MODEL_DIR / f"{cfg.tag}_last.pt"
    t_start = time.time()

    for ep in range(cfg.epochs):
        model.train()
        run = 0.0
        for noisy, _, _ in train_dl:
            noisy = noisy.to(device)
            C = noisy.shape[2]
            off = int(torch.randint(0, cfg.blind_stride, (1,)).item())
            m = blind_mask(C, cfg.blind_stride, off, device)
            x_in = noisy * (1 - m)
            inp = torch.cat([x_in, m.expand_as(noisy)], dim=1)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = model(inp)
                loss = masked_mse(pred, noisy, m.expand_as(noisy))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
        tr = run / max(1, len(train_dl))

        # ---- validation ---- #
        model.eval()
        vloss, vmetric, nb = 0.0, 0.0, 0
        with torch.no_grad():
            for noisy, clean, _ in val_dl:
                noisy = noisy.to(device)
                C = noisy.shape[2]
                off = 0
                m = blind_mask(C, cfg.blind_stride, off, device)
                x_in = noisy * (1 - m)
                inp = torch.cat([x_in, m.expand_as(noisy)], dim=1)
                pred = model(inp)
                vloss += masked_mse(pred, noisy, m.expand_as(noisy)).item()
                # val metric: SNR gain (synthetic) or -masked loss proxy (real)
                den = denoise_gather(model, noisy[:1].cpu(),
                                     cfg.blind_stride, device)
                if cfg.data == "synthetic":
                    g = (snr_db(clean[:1], den) - snr_db(clean[:1], noisy[:1].cpu()))
                    vmetric += float(g.mean())
                else:
                    s_in = local_semblance(noisy[0, 0].cpu().numpy())
                    s_out = local_semblance(den[0, 0].numpy())
                    vmetric += (s_out - s_in)
                nb += 1
        vloss /= max(1, len(val_dl))
        vmetric /= max(1, nb)
        hist["train_loss"].append(tr)
        hist["val_loss"].append(vloss)
        hist["val_metric"].append(vmetric)
        improved = vmetric > best
        if improved:
            best = vmetric
            torch.save({"model": model.state_dict(), "cfg": asdict(cfg),
                        "epoch": ep, "val_metric": best}, best_path)
        torch.save({"model": model.state_dict(), "cfg": asdict(cfg),
                    "epoch": ep}, last_path)
        mname = "SNRgain(dB)" if cfg.data == "synthetic" else "dSemblance"
        print(f"  ep {ep+1:3d}/{cfg.epochs} | train {tr:.4f} | val {vloss:.4f} "
              f"| {mname} {vmetric:+.3f}{'  *best' if improved else ''}")

    dt = time.time() - t_start
    print(f"[HELIOS] done in {dt:.1f}s | best {mname}={best:+.3f} "
          f"-> {best_path.name}")
    # load best for evaluation/figures
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    return model, hist, best, n_params, val_ds, device


# --------------------------------------------------------------------------- #
# Evaluation + figures (white bg, English, margin legends)                     #
# --------------------------------------------------------------------------- #
WHITE = "white"


def _imshow(ax, a, title, vmax=None):
    vmax = vmax or np.percentile(np.abs(a), 99) + 1e-9
    ax.imshow(a, aspect="auto", cmap="seismic", vmin=-vmax, vmax=vmax,
              interpolation="nearest")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Time sample", fontsize=8)
    ax.set_ylabel("Channel", fontsize=8)
    ax.tick_params(labelsize=7)


def figure_example(cfg, model, ds, device):
    """Noisy / Denoised / (Clean) / Residual for one example gather."""
    noisy, clean, _ = ds[0]
    noisy = noisy[None]
    den = denoise_gather(model, noisy, cfg.blind_stride, device)
    nz = noisy[0, 0].numpy()
    dn = den[0, 0].numpy()
    has_gt = cfg.data == "synthetic"
    cl = clean[0].numpy() if has_gt else None
    ncols = 4 if has_gt else 3
    fig, axs = plt.subplots(1, ncols, figsize=(3.2 * ncols, 4.2),
                            facecolor=WHITE)
    vmax = np.percentile(np.abs(nz), 99)
    _imshow(axs[0], nz, "Noisy input", vmax)
    _imshow(axs[1], dn, "HELIOS denoised", vmax)
    k = 2
    if has_gt:
        _imshow(axs[2], cl, "Clean (ground truth)", vmax)
        k = 3
    _imshow(axs[k], nz - dn, "Removed (noisy - denoised)", vmax)
    fig.suptitle("HELIOS  -  self-supervised j-invariant DAS denoising (THEIA L0)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    out = PDF_DIR / "02_helios_example_gather.pdf"
    fig.savefig(out, facecolor=WHITE)
    plt.close(fig)
    return out


def figure_metrics(cfg, model, ds, device, n=64):
    """SNR-gain distribution (synthetic) or semblance scatter (real)."""
    fig, ax = plt.subplots(figsize=(7.2, 4.6), facecolor=WHITE)
    summary = {}
    if cfg.data == "synthetic":
        gains_all, gains_p, gains_s = [], [], []
        for i in range(min(n, len(ds))):
            noisy, clean, phase = ds[i]
            den = denoise_gather(model, noisy[None], cfg.blind_stride, device)
            cl, dn, nz = clean[0].numpy(), den[0, 0].numpy(), noisy[0].numpy()
            def _snr(a):
                return 10 * np.log10((cl ** 2).sum() /
                                     (((a - cl) ** 2).sum() + 1e-10) + 1e-10)
            gains_all.append(_snr(dn) - _snr(nz))
            ph = phase[0].numpy()
            for tag, store in ((1.0, gains_p), (2.0, gains_s)):
                msk = ph == tag
                if msk.sum() > 50:
                    num = (cl[msk] ** 2).sum()
                    g = (10 * np.log10(num / (((dn[msk] - cl[msk]) ** 2).sum() + 1e-10) + 1e-10)
                         - 10 * np.log10(num / (((nz[msk] - cl[msk]) ** 2).sum() + 1e-10) + 1e-10))
                    store.append(g)
        ax.hist(gains_all, bins=24, color="#3B4CC0", alpha=0.85,
                edgecolor="white", label="all samples")
        ax.axvline(float(np.mean(gains_all)), color="#B5377A", lw=2,
                   label=f"mean {np.mean(gains_all):+.2f} dB")
        ax.set_xlabel("SNR gain (dB)", fontsize=10)
        ax.set_ylabel("Count (windows)", fontsize=10)
        ax.set_title("HELIOS SNR gain on synthetic DAS (ground-truth controlled)",
                     fontsize=11)
        summary = {
            "snr_gain_mean_db": float(np.mean(gains_all)),
            "snr_gain_std_db": float(np.std(gains_all)),
            "snr_gain_P_mean_db": float(np.mean(gains_p)) if gains_p else None,
            "snr_gain_S_mean_db": float(np.mean(gains_s)) if gains_s else None,
            "n_windows": int(min(n, len(ds))),
        }
    else:
        si, so = [], []
        for i in range(min(n, len(ds))):
            noisy, _, _ = ds[i]
            den = denoise_gather(model, noisy[None], cfg.blind_stride, device)
            si.append(local_semblance(noisy[0].numpy()))
            so.append(local_semblance(den[0, 0].numpy()))
        ax.scatter(si, so, s=18, color="#0F8B8D", alpha=0.7, label="windows")
        lim = [0, max(max(si), max(so)) * 1.05 + 1e-6]
        ax.plot(lim, lim, "--", color="#5B6470", lw=1, label="no change")
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("Local semblance - noisy", fontsize=10)
        ax.set_ylabel("Local semblance - denoised", fontsize=10)
        ax.set_title("HELIOS inter-channel coherence improvement (real DAS)",
                     fontsize=11)
        summary = {
            "semblance_in_mean": float(np.mean(si)),
            "semblance_out_mean": float(np.mean(so)),
            "semblance_delta_mean": float(np.mean(np.array(so) - np.array(si))),
            "n_windows": int(min(n, len(ds))),
        }
    # legend in the right margin so it never overlaps the data
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9,
              frameon=False)
    fig.tight_layout(rect=[0, 0, 0.80, 1])
    out = PDF_DIR / "02_helios_metrics.pdf"
    fig.savefig(out, facecolor=WHITE)
    plt.close(fig)
    return out, summary


def figure_curves(hist, data_kind):
    fig, ax1 = plt.subplots(figsize=(7.2, 4.4), facecolor=WHITE)
    ep = np.arange(1, len(hist["train_loss"]) + 1)
    ax1.plot(ep, hist["train_loss"], color="#3B4CC0", label="train loss")
    ax1.plot(ep, hist["val_loss"], color="#0F8B8D", label="val loss")
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel("Masked MSE", fontsize=10)
    ax2 = ax1.twinx()
    mlabel = "val SNR gain (dB)" if data_kind == "synthetic" else "val dSemblance"
    ax2.plot(ep, hist["val_metric"], color="#B5377A", lw=2, label=mlabel)
    ax2.set_ylabel(mlabel, fontsize=10)
    ax1.set_title("HELIOS training curves", fontsize=11)
    # combined legend placed in the bottom margin
    l1, la1 = ax1.get_legend_handles_labels()
    l2, la2 = ax2.get_legend_handles_labels()
    fig.legend(l1 + l2, la1 + la2, loc="lower center", ncol=3, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    out = PDF_DIR / "02_helios_training_curves.pdf"
    fig.savefig(out, facecolor=WHITE)
    plt.close(fig)
    return out


def figure_trace(cfg, model, ds, device):
    noisy, clean, _ = ds[0]
    den = denoise_gather(model, noisy[None], cfg.blind_stride, device)
    c = noisy.shape[1] // 2
    t = np.arange(noisy.shape[2])
    fig, ax = plt.subplots(figsize=(8.2, 3.8), facecolor=WHITE)
    ax.plot(t, noisy[0, c].numpy(), color="#9AA3AE", lw=0.8, label="noisy")
    ax.plot(t, den[0, 0, c].numpy(), color="#B5377A", lw=1.2, label="denoised")
    if cfg.data == "synthetic":
        ax.plot(t, clean[0, c].numpy(), color="#16202E", lw=1.0, ls="--",
                label="clean")
    ax.set_xlabel("Time sample", fontsize=10)
    ax.set_ylabel("Amplitude (norm.)", fontsize=10)
    ax.set_title(f"HELIOS single-channel fidelity (channel {c})", fontsize=11)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9,
              frameon=False)
    fig.tight_layout(rect=[0, 0, 0.83, 1])
    out = PDF_DIR / "02_helios_trace_overlay.pdf"
    fig.savefig(out, facecolor=WHITE)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="HELIOS - self-supervised DAS denoiser (THEIA L0)")
    ap.add_argument("--preset", choices=["smoke", "paper"], default="paper")
    ap.add_argument("--data", choices=["synthetic", "real"], default="synthetic")
    ap.add_argument("--data_dir", default="data/das_windows")
    ap.add_argument("--data_key", default="data")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    cfg = Config(data=args.data, data_dir=args.data_dir, data_key=args.data_key,
                 seed=args.seed)
    if args.preset == "smoke":
        cfg = smoke(cfg)
    if args.epochs is not None:
        cfg.epochs = args.epochs

    model, hist, best, n_params, val_ds, device = train(cfg)

    f1 = figure_example(cfg, model, val_ds, device)
    f2, summary = figure_metrics(cfg, model, val_ds, device,
                                 n=min(64, cfg.n_val))
    f3 = figure_curves(hist, cfg.data)
    f4 = figure_trace(cfg, model, val_ds, device)

    metrics = {
        "tag": cfg.tag,
        "data": cfg.data,
        "preset": args.preset,
        "params_M": round(n_params / 1e6, 3),
        "best_val_metric": best,
        "n_channels": cfg.n_channels,
        "n_time": cfg.n_time,
        "blind_stride": cfg.blind_stride,
        "epochs": cfg.epochs,
        **summary,
    }
    with open(DATA_DIR / "02_helios_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n[HELIOS] figures:")
    for p in (f1, f2, f3, f4):
        print("  ", p)
    print("[HELIOS] metrics:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
