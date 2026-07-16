# Copyright (c) 2026 Isao Kurosawa (IVXA, Japan).
# SPDX-License-Identifier: MIT
"""
04_helios_n_ablation_summary.py
===============================================================================
HELIOS-N ablation summary -- the paper's headline comparison figure.

WHAT THIS SCRIPT DOES
---------------------
Reads the per-mode metrics written by Script 03
(data/03_helios_n_metrics_{n2n,polar,tf}.json) and assembles ONE publication
figure + a summary table contrasting the self-supervised variants against the
supervised upper bound:

  LEFT  : median SNR gain (dB) with IQR whiskers  -- N2N vs polar vs tf vs
          supervised. N2N is highlighted.
  RIGHT : arrival timing bias |P| (ms) -- bandpass-only / N2N / polar / tf /
          supervised, with the Utah-FORGE 138 ms failure line. This is the
          decisive panel: polar/tf reach mid SNR but shift picks by 140-250 ms
          (the FORGE failure mode); only N2N keeps both high SNR and low bias.

The point of the figure: SNR alone makes the variants look close, but the
timing panel shows N2N is the only self-supervised option that is safe to feed
downstream.

INPUTS  (any subset present is fine)
  data/03_helios_n_metrics_n2n.json
  data/03_helios_n_metrics_polar.json
  data/03_helios_n_metrics_tf.json
  (the supervised numbers are carried inside each of the above)

OUTPUTS
  PDF/04_helios_n_ablation_summary.pdf   (white bg, English, margin legend)
  data/04_helios_n_ablation_summary.csv  (the table)

CONVENTIONS: figures -> PDF, white background, English labels, legends in the
margin. Affiliation: IVXA, Japan.

RUN
---
  uv run python src/04_helios_n_ablation_summary.py
===============================================================================
"""

from __future__ import annotations
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR, PDF_DIR = ROOT / "data", ROOT / "PDF"
PDF_DIR.mkdir(parents=True, exist_ok=True)
WHITE = "white"

C = {"n2n": "#B5377A", "polar": "#3B4CC0", "tf": "#0F8B8D",
     "supervised": "#9AA3AE", "bandpass-only": "#C7CDD4"}
LABEL = {"n2n": "N2N (label-free)", "polar": "polar", "tf": "tf",
         "supervised": "supervised", "bandpass-only": "bandpass-only"}
FORGE_MS = 138.0


def load_mode(mode):
    p = DATA_DIR / f"03_helios_n_metrics_{mode}.json"
    if not p.exists():
        return None
    return json.load(open(p))


def main():
    modes = ["n2n", "polar", "tf"]
    data = {m: load_mode(m) for m in modes}
    present = [m for m in modes if data[m] is not None]
    if not present:
        print("[ablation] no per-mode metrics found in data/. Run Script 03 "
              "with --eval_only for each --ssl_mode first.")
        return

    # supervised numbers are carried inside any present file
    any_d = data[present[0]]
    sup_med = any_d.get("supervised_gain_median_db")
    sup_tb = any_d.get("timing_bias_ms__supervised", {}).get("P_abs_mean")
    bp_tb = any_d.get("timing_bias_ms__bandpass-only", {}).get("P_abs_mean")

    # ---- assemble rows ---------------------------------------------------- #
    snr_methods, snr_med, snr_lo, snr_hi = [], [], [], []
    for m in present:
        d = data[m]
        med = d.get("selfsup_gain_median_db")
        iqr = d.get("selfsup_gain_iqr_db") or [med, med]
        snr_methods.append(m); snr_med.append(med)
        snr_lo.append(med - iqr[0]); snr_hi.append(iqr[1] - med)
    if sup_med is not None:
        snr_methods.append("supervised"); snr_med.append(sup_med)
        snr_lo.append(0); snr_hi.append(0)

    tb_methods, tb_val = [], []
    if bp_tb is not None:
        tb_methods.append("bandpass-only"); tb_val.append(bp_tb)
    for m in present:
        tb = data[m].get("timing_bias_ms__HELIOS-N self-sup", {}).get("P_abs_mean")
        if tb is not None:
            tb_methods.append(m); tb_val.append(tb)
    if sup_tb is not None:
        tb_methods.append("supervised"); tb_val.append(sup_tb)

    # ---- figure ----------------------------------------------------------- #
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.8), facecolor=WHITE)

    xL = np.arange(len(snr_methods))
    axL.bar(xL, snr_med, yerr=[snr_lo, snr_hi], capsize=4,
            color=[C[m] for m in snr_methods],
            edgecolor="white", linewidth=0.8)
    for x, v in zip(xL, snr_med):
        axL.text(x, v + 0.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)
    axL.set_xticks(xL); axL.set_xticklabels([LABEL[m] for m in snr_methods],
                                            fontsize=9, rotation=12)
    axL.set_ylabel("Median SNR gain (dB)  [whiskers = IQR]", fontsize=10)
    axL.set_title("(a) Denoising SNR gain", fontsize=11)
    axL.axhline(0, color="#16202E", lw=0.6)
    axL.set_ylim(0, max(snr_med) * 1.18 + 1)

    xR = np.arange(len(tb_methods))
    axR.bar(xR, tb_val, color=[C[m] for m in tb_methods],
            edgecolor="white", linewidth=0.8)
    for x, v in zip(xR, tb_val):
        axR.text(x, v + 3, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5)
    axR.axhline(FORGE_MS, color="#C0392B", lw=1.4, ls="--",
                label=f"Utah-FORGE failure ({FORGE_MS:.0f} ms)")
    axR.set_xticks(xR); axR.set_xticklabels([LABEL[m] for m in tb_methods],
                                            fontsize=9, rotation=12)
    axR.set_ylabel("Arrival timing bias |P|  (ms)", fontsize=10)
    axR.set_title("(b) Pick-timing safety", fontsize=11)
    axR.legend(loc="upper left", fontsize=8.5, frameon=False)

    fig.suptitle("HELIOS-N: only label-free N2N keeps high SNR AND low timing bias",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = PDF_DIR / "04_helios_n_ablation_summary.pdf"
    fig.savefig(out, facecolor=WHITE); plt.close(fig)

    # ---- table ------------------------------------------------------------ #
    rows = [["method", "median_snr_gain_db", "iqr_lo_db", "iqr_hi_db",
             "timing_bias_absP_ms"]]
    tb_map = dict(zip(tb_methods, tb_val))
    for m in present + (["supervised"] if sup_med is not None else []):
        if m == "supervised":
            rows.append([m, f"{sup_med:.2f}", "", "", f"{sup_tb:.1f}"
                         if sup_tb is not None else ""])
        else:
            d = data[m]; iqr = d.get("selfsup_gain_iqr_db") or [None, None]
            rows.append([LABEL[m], f"{d['selfsup_gain_median_db']:.2f}",
                         f"{iqr[0]:.2f}", f"{iqr[1]:.2f}",
                         f"{tb_map.get(m, float('nan')):.1f}"])
    with open(DATA_DIR / "04_helios_n_ablation_summary.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)

    print(f"[ablation] wrote {out}")
    print("[ablation] table:")
    for r in rows:
        print("   " + "  ".join(str(c).ljust(18) for c in r))


if __name__ == "__main__":
    main()
