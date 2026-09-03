# Copyright (c) 2026 Isao Kurosawa (IVXA, Japan).
# SPDX-License-Identifier: MIT
"""
06_helios_n_extended_eval.py
===============================================================================
HELIOS-N extended evaluation — statistical rigor for the paper's Results.

Adds three analyses on top of Scripts 03/05, reusing the trained checkpoints
(no retraining):

  (1) CONTINUOUS input-SNR dependence: median SNR gain as a function of input
      SNR (fine bins), with 95% bootstrap confidence bands, for N2N and the
      supervised baseline. Replaces the coarse 5-bin view with a curve.

  (2) BOOTSTRAP confidence intervals for the headline numbers (median N2N gain,
      median supervised gain, and the N2N-vs-supervised gap), so the "within
      1.6 dB" claim carries an interval, not a point estimate.

  (3) NOISE SPECTRAL CHARACTER: N2N SNR gain split by the spectral character of
      the added noise (low-frequency-dominated vs broadband vs high-frequency-
      dominated, by terciles of the 1-8 Hz energy fraction), with bootstrap CIs.
      We label by measured spectral character, not by asserted physical source.

OUTPUTS
  PDF/06_helios_n_snr_curve.pdf        (continuous SNR-gain vs input SNR + CI)
  PDF/06_helios_n_noise_character.pdf  (N2N gain by noise spectral tercile)
  data/06_helios_n_extended_eval.json  (bootstrap CIs + per-bin values)

RUN
  uv run python src/06_helios_n_extended_eval.py --data stead --device cuda \
     --ssl_mode n2n --n_eval 512 \
     --stead_hdf5 $STEAD_DIR/chunk2.hdf5 --stead_csv $STEAD_DIR/chunk2.csv \
     --stead_noise_hdf5 $STEAD_DIR/chunk1.hdf5 --stead_noise_csv $STEAD_DIR/chunk1.csv \
     --noise_mode chunk
===============================================================================
"""

from __future__ import annotations
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR, DATA_DIR, MODEL_DIR = ROOT / "PDF", ROOT / "data", ROOT / "models"
WHITE = "white"

_spec = importlib.util.spec_from_file_location(
    "helios03", ROOT / "src" / "03_helios_n_selfsup_3c.py")
h3 = importlib.util.module_from_spec(_spec)
sys.modules["helios03"] = h3
_spec.loader.exec_module(h3)


def boot_ci(vals, stat=np.median, B=2000, seed=0):
    v = np.asarray(vals, float)
    if v.size == 0:
        return None, None, None
    rng = np.random.default_rng(seed)
    bs = np.array([stat(v[rng.integers(0, v.size, v.size)]) for _ in range(B)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(stat(v)), float(lo), float(hi)


def lowfreq_frac(noise, fs, lo=1.0, mid=8.0, hi=45.0):
    P = (np.abs(np.fft.rfft(noise, axis=1)) ** 2).sum(0)   # 3C power spectrum
    f = np.fft.rfftfreq(noise.shape[1], 1 / fs)
    band = (f >= lo) & (f <= hi)
    low = (f >= lo) & (f <= mid)
    return float(P[low].sum() / (P[band].sum() + 1e-12))


def load_model(path, out_ch, cfg, device, out_act=None):
    if not path.exists():
        return None
    ck = torch.load(path, map_location=device)
    c = ck.get("cfg", {})
    m = h3.ResUNet2D(6, out_ch, c.get("base_ch", cfg.base_ch),
                     c.get("depth", cfg.depth),
                     c.get("attn_bottleneck", cfg.attn_bottleneck),
                     out_act=out_act).to(device)
    m.load_state_dict(ck["model"]); m.eval()
    return m


def main():
    ap = argparse.ArgumentParser(description="HELIOS-N extended evaluation")
    ap.add_argument("--data", choices=["synthetic", "stead"], default="synthetic")
    ap.add_argument("--stead_hdf5", default=""); ap.add_argument("--stead_csv", default="")
    ap.add_argument("--stead_noise_hdf5", default=""); ap.add_argument("--stead_noise_csv", default="")
    ap.add_argument("--noise_mode", default="auto")
    ap.add_argument("--ssl_mode", default="n2n")
    ap.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    ap.add_argument("--n_eval", type=int, default=512)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--min_input_snr_db", type=float, default=-15.0)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    cfg = h3.Config(data=args.data, stead_hdf5=args.stead_hdf5, stead_csv=args.stead_csv,
                    stead_noise_hdf5=args.stead_noise_hdf5, stead_noise_csv=args.stead_noise_csv,
                    noise_mode=args.noise_mode, ssl_mode=args.ssl_mode, seed=args.seed)
    if args.device != "auto":
        cfg.device = args.device
    device = torch.device(cfg.device)
    win = h3.make_window(cfg.n_fft, device)

    p_self = MODEL_DIR / f"helios_n_selfsup_{cfg.ssl_mode}_best.pt"
    if not p_self.exists():
        p_self = MODEL_DIR / "helios_n_selfsup_best.pt"
    m_self = load_model(p_self, 6, cfg, device)
    m_sup = load_model(MODEL_DIR / "helios_n_supervised_best.pt", 3, cfg, device,
                       out_act="sigmoid")
    if m_self is None:
        print("[extended] no N2N checkpoint found; train Script 03 first."); return
    print(f"[extended] loaded {p_self.name}"
          f"{' + supervised' if m_sup is not None else ''}")

    _, val_ds = h3.build_ds(cfg)
    n = min(args.n_eval, len(val_ds))

    insnr, g_self, g_sup, lf = [], [], [], []
    for i in range(n):
        noisy, clean, phase, _ = val_ds[i]
        cl, nz = clean.numpy(), noisy.numpy()
        s0 = h3.snr_np(cl, nz)
        if not np.isfinite(s0) or s0 < args.min_input_snr_db:
            continue
        ds = h3.denoise_selfsup(m_self, noisy[None], cfg, win, device)[0].numpy()
        insnr.append(s0)
        g_self.append(h3.snr_np(cl, ds) - s0)
        if m_sup is not None:
            dsu = h3.denoise_supervised(m_sup, noisy[None], cfg, win, device)[0].numpy()
            g_sup.append(h3.snr_np(cl, dsu) - s0)
        lf.append(lowfreq_frac(nz - cl, cfg.fs))
    insnr = np.array(insnr); g_self = np.array(g_self); lf = np.array(lf)
    g_sup = np.array(g_sup) if g_sup else None

    # ---- (1) continuous SNR curve with bootstrap CI ---------------------- #
    # robust range: ignore input-SNR outliers (a few records have huge SNR)
    lo_e, hi_e = np.percentile(insnr, [2, 98])
    edges = np.linspace(lo_e, hi_e, 11)
    centers = 0.5 * (edges[:-1] + edges[1:])
    def curve(gains):
        med, lo, hi = [], [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (insnr >= a) & (insnr < b)
            e, l, h = boot_ci(gains[m], np.median, args.n_boot, args.seed) if m.sum() >= 3 else (np.nan, np.nan, np.nan)
            med.append(e); lo.append(l); hi.append(h)
        return np.array(med), np.array(lo), np.array(hi)
    ms, ls, hs = curve(g_self)
    fig, ax = plt.subplots(figsize=(8.4, 4.8), facecolor=WHITE)
    ax.scatter(insnr, g_self, s=9, alpha=0.25, color="#B5377A")
    ax.plot(centers, ms, "-o", color="#B5377A", ms=4, label="N2N (median)")
    ax.fill_between(centers, ls, hs, color="#B5377A", alpha=0.18, label="N2N 95% CI")
    if g_sup is not None:
        ms2, ls2, hs2 = curve(g_sup)
        ax.plot(centers, ms2, "-s", color="#9AA3AE", ms=4, label="supervised (median)")
        ax.fill_between(centers, ls2, hs2, color="#9AA3AE", alpha=0.18)
    ax.axhline(0, color="#16202E", lw=0.6)
    ax.set_xlim(lo_e - 1, hi_e + 1)
    # robust y-limits: frame the curves, not scatter outliers
    ys = [v for v in list(ls) + list(hs) if np.isfinite(v)]
    if g_sup is not None:
        ys += [v for v in list(ls2) + list(hs2) if np.isfinite(v)]
    ax.set_ylim(min(ys) - 3, max(ys) + 3)
    ax.set_xlabel("Input SNR (dB)", fontsize=10)
    ax.set_ylabel("SNR gain (dB)", fontsize=10)
    ax.set_title("Continuous SNR-gain dependence (95% bootstrap CI)", fontsize=11)
    ax.legend(loc="lower left", fontsize=9, frameon=False)
    fig.tight_layout()
    out1 = PDF_DIR / "06_helios_n_snr_curve.pdf"
    fig.savefig(out1, facecolor=WHITE); plt.close(fig)

    # ---- (2) global bootstrap CIs ---------------------------------------- #
    e_self, l_self, h_self = boot_ci(g_self, np.median, args.n_boot, args.seed)
    gap = None
    if g_sup is not None:
        e_sup, l_sup, h_sup = boot_ci(g_sup, np.median, args.n_boot, args.seed)
        # paired gap CI (supervised - N2N) on the common index set
        k = min(len(g_self), len(g_sup))
        d = g_sup[:k] - g_self[:k]
        e_gap, l_gap, h_gap = boot_ci(d, np.median, args.n_boot, args.seed)
        gap = {"median": e_gap, "ci95": [l_gap, h_gap]}
    else:
        e_sup = l_sup = h_sup = None

    # ---- (3) noise spectral character (terciles of low-freq fraction) ---- #
    q1, q2 = np.percentile(lf, [33.3, 66.7])
    groups = [("low-freq dominated", lf >= q2),
              ("broadband", (lf >= q1) & (lf < q2)),
              ("high-freq dominated", lf < q1)]
    names, gm, glo, ghi, cnt = [], [], [], [], []
    for nm, msk in groups:
        e, l, h = boot_ci(g_self[msk], np.median, args.n_boot, args.seed)
        names.append(nm); gm.append(e); glo.append(l); ghi.append(h); cnt.append(int(msk.sum()))
    fig, ax = plt.subplots(figsize=(7.6, 4.4), facecolor=WHITE)
    x = np.arange(len(names))
    yerr = [np.array(gm) - np.array(glo), np.array(ghi) - np.array(gm)]
    ax.bar(x, gm, yerr=yerr, capsize=4, color="#B5377A", edgecolor="white")
    for xi, g, hi_v, c in zip(x, gm, ghi, cnt):
        ax.text(xi, hi_v + 0.25, f"{g:.1f} dB\n(n={c})", ha="center",
                va="bottom", fontsize=9.5)
    ax.set_ylim(0, max(ghi) + 2.4)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("N2N median SNR gain (dB, 95% CI)", fontsize=10)
    ax.set_title("N2N gain by noise spectral character", fontsize=11)
    fig.tight_layout()
    out2 = PDF_DIR / "06_helios_n_noise_character.pdf"
    fig.savefig(out2, facecolor=WHITE); plt.close(fig)

    metrics = {
        "n_eval": int(len(g_self)), "n_boot": args.n_boot, "ssl_mode": cfg.ssl_mode,
        "n2n_median_gain_db": e_self, "n2n_median_gain_ci95": [l_self, h_self],
        "supervised_median_gain_db": e_sup,
        "supervised_median_gain_ci95": [l_sup, h_sup] if e_sup is not None else None,
        "supervised_minus_n2n_gap_db": gap,
        "snr_curve_centers": centers.tolist(),
        "snr_curve_n2n_median": ms.tolist(),
        "snr_curve_n2n_ci95_lo": ls.tolist(), "snr_curve_n2n_ci95_hi": hs.tolist(),
        "noise_character": {nm: {"median": g, "ci95": [l, hh], "n": c}
                            for nm, g, l, hh, c in zip(names, gm, glo, ghi, cnt)},
    }
    with open(DATA_DIR / "06_helios_n_extended_eval.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[extended] wrote {out1}\n[extended] wrote {out2}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
