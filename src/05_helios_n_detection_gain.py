# Copyright (c) 2026 Isao Kurosawa (IVXA, Japan).
# SPDX-License-Identifier: MIT
"""
05_helios_n_detection_gain.py
===============================================================================
HELIOS-N downstream DETECTION-GAIN experiment.

WHY
---
The paper's claim is that N2N denoising is a *detection / weak-event front-end*.
This script makes that operational: it runs the SAME classic STA/LTA detector on
(1) the bandpass-only record and (2) the N2N-denoised record, and measures how
much more often a weak event is detected after denoising. Denoising is judged by
DOWNSTREAM CATALOG COMPLETENESS, not SNR.

METHOD
------
- Reuse the trained N2N model + the STEAD loader from Script 03.
- For each record: 3C energy -> STA/LTA (nsta / nlta seconds). A record counts as
  DETECTED at threshold tau if the STA/LTA peak within +/- tol of the true P
  arrival reaches tau. The same detector/threshold is applied to both inputs
  (fair comparison).
- Bin by input SNR: the gain should concentrate on weak (low-SNR) events.

OUTPUTS
  PDF/05_helios_n_detection_gain.pdf   (a) detection rate vs input SNR;
                                        (b) STA/LTA peak at P, bandpass vs N2N
  data/05_helios_n_detection_gain.json (rates, extra-events, peak gain)

HONEST NOTES
- STA/LTA on 3C energy; fixed tau; tolerance +/- tol (measures DETECTION, not
  precise timing -- timing safety is covered by the timing-bias diagnostic).
- "clean" P location comes from STEAD metadata (phase mask from Script 03).

RUN
---
  uv run python src/05_helios_n_detection_gain.py --data stead --device cuda \
     --ssl_mode n2n \
     --stead_hdf5 $STEAD_DIR/chunk2.hdf5 --stead_csv $STEAD_DIR/chunk2.csv \
     --stead_noise_hdf5 $STEAD_DIR/chunk1.hdf5 --stead_noise_csv $STEAD_DIR/chunk1.csv \
     --noise_mode chunk
===============================================================================
"""

from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import sys

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR, DATA_DIR, MODEL_DIR = ROOT / "PDF", ROOT / "data", ROOT / "models"
WHITE = "white"

# import Script 03 as a module (filename starts with a digit -> importlib)
_spec = importlib.util.spec_from_file_location(
    "helios03", ROOT / "src" / "03_helios_n_selfsup_3c.py")
h3 = importlib.util.module_from_spec(_spec)
sys.modules["helios03"] = h3          # required: dataclass resolves via sys.modules
_spec.loader.exec_module(h3)


def sta_lta(energy, nsta, nlta):
    """Classic STA/LTA ratio on a 1D energy trace."""
    sta = uniform_filter1d(energy, nsta, mode="nearest")
    lta = uniform_filter1d(energy, nlta, mode="nearest")
    return sta / (lta + 1e-9)


def p_sample_from_phase(ph):
    """Recover the true P sample from Script 03's phase mask (P window pre=50)."""
    idx = np.where(ph == 1.0)[0]
    return int(idx.min() + 50) if idx.size else None


def peak_near(cf, p, tol):
    lo, hi = max(0, p - tol), min(len(cf), p + tol)
    return float(cf[lo:hi].max()) if hi > lo else 0.0


def main():
    ap = argparse.ArgumentParser(description="HELIOS-N detection-gain (STA/LTA)")
    ap.add_argument("--data", choices=["synthetic", "stead"], default="synthetic")
    ap.add_argument("--stead_hdf5", default=""); ap.add_argument("--stead_csv", default="")
    ap.add_argument("--stead_noise_hdf5", default=""); ap.add_argument("--stead_noise_csv", default="")
    ap.add_argument("--noise_mode", default="auto")
    ap.add_argument("--ssl_mode", default="n2n")
    ap.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    ap.add_argument("--n_eval", type=int, default=256)
    ap.add_argument("--nsta", type=float, default=0.5)   # seconds
    ap.add_argument("--nlta", type=float, default=5.0)   # seconds
    ap.add_argument("--tau", type=float, default=4.0)    # detection threshold
    ap.add_argument("--tol", type=float, default=0.5)    # seconds around true P
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    cfg = h3.Config(data=args.data, stead_hdf5=args.stead_hdf5, stead_csv=args.stead_csv,
                    stead_noise_hdf5=args.stead_noise_hdf5, stead_noise_csv=args.stead_noise_csv,
                    noise_mode=args.noise_mode, ssl_mode=args.ssl_mode, seed=args.seed)
    if args.device != "auto":
        cfg.device = args.device
    device = torch.device(cfg.device)
    win = h3.make_window(cfg.n_fft, device)
    nsta, nlta, tol = int(args.nsta * cfg.fs), int(args.nlta * cfg.fs), int(args.tol * cfg.fs)

    # load N2N model (per-mode name, legacy fallback)
    p_ck = MODEL_DIR / f"helios_n_selfsup_{cfg.ssl_mode}_best.pt"
    if not p_ck.exists():
        p_ck = MODEL_DIR / "helios_n_selfsup_best.pt"
    if not p_ck.exists():
        print("[detection] no checkpoint found; train Script 03 first."); return
    ck = torch.load(p_ck, map_location=device)
    c = ck.get("cfg", {})
    model = h3.ResUNet2D(6, 6, c.get("base_ch", cfg.base_ch), c.get("depth", cfg.depth),
                         c.get("attn_bottleneck", cfg.attn_bottleneck)).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    print(f"[detection] loaded {p_ck.name}")

    _, val_ds = h3.build_ds(cfg)
    n = min(args.n_eval, len(val_ds))

    rows = []   # (in_snr, det_bp, det_dn, peak_bp, peak_dn)
    for i in range(n):
        noisy, clean, phase, _ = val_ds[i]
        cl, nz, ph = clean.numpy(), noisy.numpy(), phase.numpy()
        p = p_sample_from_phase(ph)
        if p is None:
            continue
        in_snr = h3.snr_np(cl, nz)
        dn = h3.denoise_selfsup(model, noisy[None], cfg, win, device)[0].numpy()
        cf_bp = sta_lta((nz ** 2).sum(0), nsta, nlta)
        cf_dn = sta_lta((dn ** 2).sum(0), nsta, nlta)
        pk_bp, pk_dn = peak_near(cf_bp, p, tol), peak_near(cf_dn, p, tol)
        rows.append((in_snr, pk_bp >= args.tau, pk_dn >= args.tau, pk_bp, pk_dn))

    rows = [r for r in rows if np.isfinite(r[0])]
    arr = np.array([[r[0], r[1], r[2], r[3], r[4]] for r in rows], float)
    det_bp, det_dn = arr[:, 1].mean(), arr[:, 2].mean()
    extra = int(arr[:, 2].sum() - arr[:, 1].sum())

    # bin by input SNR
    edges = np.array([-20, -10, -5, 0, 5, 20], float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    rate_bp, rate_dn, counts = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (arr[:, 0] >= a) & (arr[:, 0] < b)
        counts.append(int(m.sum()))
        rate_bp.append(float(arr[m, 1].mean()) if m.any() else np.nan)
        rate_dn.append(float(arr[m, 2].mean()) if m.any() else np.nan)

    # ---- figure ---------------------------------------------------------- #
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.5), facecolor=WHITE)
    axL.plot(centers, rate_bp, "-o", color="#9AA3AE", label="bandpass-only")
    axL.plot(centers, rate_dn, "-o", color="#B5377A", label="N2N denoised")
    for x, c1, c2, nsub in zip(centers, rate_bp, rate_dn, counts):
        axL.annotate(f"n={nsub}", (x, min(c1, c2) - 0.06), fontsize=7,
                     ha="center", color="#5B6470")
    axL.set_xlabel("Input SNR (dB, bin centre)", fontsize=10)
    axL.set_ylabel(f"Detection rate  (STA/LTA \u2265 {args.tau:g})", fontsize=10)
    axL.set_ylim(-0.05, 1.05)
    axL.set_title("(a) Weak-event detection vs SNR", fontsize=11)
    axL.legend(loc="lower right", fontsize=9, frameon=False)

    lim = [0, max(arr[:, 3:5].max(), args.tau) * 1.05]
    axR.scatter(arr[:, 3], arr[:, 4], s=14, alpha=0.5, color="#3B4CC0")
    axR.plot(lim, lim, "--", color="#5B6470", lw=1, label="no change")
    axR.axhline(args.tau, color="#C0392B", lw=1, ls=":")
    axR.axvline(args.tau, color="#C0392B", lw=1, ls=":", label=f"\u03c4={args.tau:g}")
    axR.set_xlim(lim); axR.set_ylim(lim)
    axR.set_xlabel("STA/LTA peak at P - bandpass", fontsize=10)
    axR.set_ylabel("STA/LTA peak at P - N2N", fontsize=10)
    axR.set_title("(b) Detection statistic at P", fontsize=11)
    axR.legend(loc="upper left", fontsize=8.5, frameon=False)

    fig.suptitle(f"HELIOS-N detection gain: {det_bp*100:.0f}% \u2192 {det_dn*100:.0f}% "
                 f"detected (+{extra} events, n={len(arr)})", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = PDF_DIR / "05_helios_n_detection_gain.pdf"
    fig.savefig(out, facecolor=WHITE); plt.close(fig)

    peak_gain = float(np.median(arr[:, 4] / (arr[:, 3] + 1e-9)))
    metrics = {
        "n_eval": int(len(arr)), "tau": args.tau, "nsta_s": args.nsta,
        "nlta_s": args.nlta, "tol_s": args.tol, "ssl_mode": cfg.ssl_mode,
        "detection_rate_bandpass": det_bp, "detection_rate_n2n": det_dn,
        "extra_events_detected": extra,
        "relative_increase": float((det_dn - det_bp) / (det_bp + 1e-9)),
        "median_stalta_peak_gain": peak_gain,
        "snr_bin_centers": centers.tolist(),
        "rate_bandpass_by_bin": rate_bp, "rate_n2n_by_bin": rate_dn,
        "counts_by_bin": counts,
    }
    with open(DATA_DIR / "05_helios_n_detection_gain.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[detection] wrote {out}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
