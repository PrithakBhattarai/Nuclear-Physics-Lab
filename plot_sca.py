"""
Plotting script for Single-Channel Analyzer (SCA) Lab Report
Nuclear and Particle Physics Lab - UTA
Run this script to generate all plots for the SCA lab report.
Outputs: sca_plateau_tl204.png, sca_plateau_cs137.png, sca_plateau_co60.png,
         sca_histogram_tl204.png, sca_histogram_cs137.png, sca_histogram_co60.png,
         sca_all_plateau.png
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ─────────────────────────────────────────────
# 1. Parse the SCA data from SCA.tsv
# ─────────────────────────────────────────────
data_rows = []
with open("SCA.tsv") as fh:
    for line in fh:
        parts = line.strip().split('\t')
        if len(parts) >= 3:
            try:
                data_rows.append((int(parts[0]), int(parts[1]), int(parts[2])))
            except ValueError:
                pass

# The file contains three sequential 100-run blocks:
#   rows   0-99  : Unknown source (Tl-204), high voltage 200–1190 V
#   rows 100-199 : Cs-137,                  high voltage 200–1190 V
#   rows 200-299 : Co-60,                   high voltage 200–1190 V
tl_v   = np.array([r[1] for r in data_rows[:100]])
tl_n   = np.array([r[2] for r in data_rows[:100]])

cs_v   = np.array([r[1] for r in data_rows[100:200]])
cs_n   = np.array([r[2] for r in data_rows[100:200]])

co_v   = np.array([r[1] for r in data_rows[200:300]])
co_n   = np.array([r[2] for r in data_rows[200:300]])

# Count-rate (counts per second; each run was 20 s)
t_live = 20.0
tl_r   = tl_n / t_live
cs_r   = cs_n / t_live
co_r   = co_n / t_live

# Poisson uncertainties on counts → uncertainty on rate
tl_err = np.sqrt(tl_n) / t_live
cs_err = np.sqrt(cs_n) / t_live
co_err = np.sqrt(co_n) / t_live

# ─────────────────────────────────────────────
# 2. Plot settings
# ─────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 12,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'legend.fontsize': 10,
    'figure.dpi': 150,
})

colors = {'tl': '#1f77b4', 'cs': '#d62728', 'co': '#2ca02c'}

# ─────────────────────────────────────────────
# 3. Individual plateau curves
# ─────────────────────────────────────────────
def plateau_plot(voltage, rate, err, label, color, filename):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.errorbar(voltage, rate, yerr=err, fmt='o', markersize=3.5,
                color=color, ecolor=color, elinewidth=0.8,
                capsize=2, label=label, zorder=3)
    ax.set_xlabel("High Voltage (V)")
    ax.set_ylabel("Count Rate (counts s$^{-1}$)")
    ax.set_title(f"Voltage Plateau Curve — {label}")
    mean_r = np.mean(rate)
    ax.axhline(mean_r, color='gray', linestyle='--', linewidth=1,
               label=f"Mean = {mean_r:.2f} s$^{{-1}}$")
    ax.legend()
    ax.grid(True, linestyle=':', alpha=0.5)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)
    print(f"Saved {filename}")

plateau_plot(tl_v, tl_r, tl_err, "Tl-204 (unknown)", colors['tl'], "sca_plateau_tl204.png")
plateau_plot(cs_v, cs_r, cs_err, "Cs-137",            colors['cs'], "sca_plateau_cs137.png")
plateau_plot(co_v, co_r, co_err, "Co-60",             colors['co'], "sca_plateau_co60.png")

# ─────────────────────────────────────────────
# 4. Combined plateau figure (3 panels)
# ─────────────────────────────────────────────
fig, axes = plt.subplots(3, 1, figsize=(8, 11), sharex=True)
datasets = [
    (tl_v, tl_r, tl_err, "Tl-204 (unknown)", colors['tl']),
    (cs_v, cs_r, cs_err, "Cs-137",            colors['cs']),
    (co_v, co_r, co_err, "Co-60",             colors['co']),
]
for ax, (v, r, e, lbl, col) in zip(axes, datasets):
    ax.errorbar(v, r, yerr=e, fmt='o', markersize=3, color=col,
                ecolor=col, elinewidth=0.7, capsize=2, label=lbl)
    ax.axhline(np.mean(r), color='gray', linestyle='--', linewidth=0.9,
               label=f"Mean = {np.mean(r):.2f} s$^{{-1}}$")
    ax.set_ylabel("Count Rate (s$^{-1}$)")
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, linestyle=':', alpha=0.45)
axes[-1].set_xlabel("High Voltage (V)")
fig.suptitle("Voltage Plateau Scans — SCA Experiment", fontsize=14, y=1.01)
fig.tight_layout()
fig.savefig("sca_all_plateau.png", dpi=150, bbox_inches='tight')
plt.close(fig)
print("Saved sca_all_plateau.png")

# ─────────────────────────────────────────────
# 5. Count-distribution histograms
# ─────────────────────────────────────────────
def gaussian(x, A, mu, sigma):
    return A * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

def hist_plot(counts, label, color, filename):
    counts = counts.astype(float)
    mu_data  = np.mean(counts)
    std_data = np.std(counts, ddof=1)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    n_bins = max(10, int(np.sqrt(len(counts))) + 2)
    n, bins, _ = ax.hist(counts, bins=n_bins, color=color, alpha=0.7,
                         edgecolor='white', linewidth=0.6, label='Measured')

    # Overlay Gaussian fit
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    try:
        p0 = [n.max(), mu_data, std_data]
        popt, _ = curve_fit(gaussian, bin_centers, n, p0=p0, maxfev=5000)
        x_fit = np.linspace(bins[0], bins[-1], 400)
        ax.plot(x_fit, gaussian(x_fit, *popt), 'k-', linewidth=1.6,
                label=f"Gaussian fit\n$\\mu$={popt[1]:.1f}, $\\sigma$={popt[2]:.1f}")
    except Exception:
        pass

    ax.axvline(mu_data, color='navy', linestyle='--', linewidth=1.2,
               label=f"Mean = {mu_data:.1f}")
    ax.set_xlabel("Counts per 20 s Run")
    ax.set_ylabel("Frequency")
    ax.set_title(f"Count Distribution — {label}  ($\\sqrt{{N}}$ = {np.sqrt(mu_data):.1f})")
    ax.legend()
    ax.grid(True, linestyle=':', alpha=0.4)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)
    print(f"Saved {filename}")

hist_plot(tl_n, "Tl-204 (unknown)", colors['tl'], "sca_histogram_tl204.png")
hist_plot(cs_n, "Cs-137",            colors['cs'], "sca_histogram_cs137.png")
hist_plot(co_n, "Co-60",             colors['co'], "sca_histogram_co60.png")

# ─────────────────────────────────────────────
# 6. Summary statistics printout
# ─────────────────────────────────────────────
print("\n--- Summary Statistics ---")
for name, counts in [("Tl-204", tl_n), ("Cs-137", cs_n), ("Co-60", co_n)]:
    mu  = np.mean(counts)
    std = np.std(counts, ddof=1)
    print(f"{name}: mean={mu:.2f}, std={std:.2f}, sqrt(mean)={np.sqrt(mu):.2f}, "
          f"std/sqrt(mean)={std/np.sqrt(mu):.3f}")