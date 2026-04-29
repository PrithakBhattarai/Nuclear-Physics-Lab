"""
Plotting script for Multi-Channel Analyzer (MCA) Lab Report
Nuclear and Particle Physics Lab - UTA
Run this script to generate all plots for the MCA lab report.

Required files in the same directory:
  Preliminary.tsv, cesium.tsv, cobalt.tsv, unknown.tsv

Outputs:
  mca_spectrum_preliminary.png
  mca_spectrum_cesium.png
  mca_spectrum_cobalt.png
  mca_spectrum_unknown.png
  mca_calibration.png
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.optimize import curve_fit

# ─────────────────────────────────────────────
# 0. Helper functions
# ─────────────────────────────────────────────
def parse_mca(filename):
    """Parse a UTA MCA .tsv file.
    Returns: (meta dict, DataFrame with columns Channel, Energy, Counts)
    """
    lines = open(filename).readlines()
    meta = {}
    for line in lines[:24]:
        if '\t' in line:
            parts = line.strip().split('\t')
            meta[parts[0].rstrip(':')] = parts[1].strip() if len(parts) > 1 else ''
    rows = []
    for line in lines[25:]:
        parts = line.strip().split('\t')
        if len(parts) == 3:
            try:
                rows.append((int(parts[0]), float(parts[1]), int(parts[2])))
            except ValueError:
                pass
    channel = np.array([r[0] for r in rows])
    energy  = np.array([r[1] for r in rows])
    counts  = np.array([r[2] for r in rows])
    return meta, channel, energy, counts


def gaussian(x, A, mu, sigma, bg):
    return A * np.exp(-0.5 * ((x - mu) / sigma) ** 2) + bg


def fit_peak(energy, counts, center_keV, window_keV=60):
    """Fit a Gaussian to a photopeak and return (centroid, FWHM, fit curve)."""
    mask = (energy > center_keV - window_keV) & (energy < center_keV + window_keV)
    x = energy[mask]
    y = counts[mask].astype(float)
    if len(x) < 8:
        return None, None, None, None
    bg = np.percentile(y, 20)
    A0 = y.max() - bg
    try:
        popt, _ = curve_fit(gaussian, x, y,
                            p0=[A0, center_keV, 15, bg],
                            bounds=([0, center_keV - window_keV, 1, 0],
                                    [np.inf, center_keV + window_keV, 120, np.inf]),
                            maxfev=8000)
        fwhm = 2.355 * popt[2]
        x_fit = np.linspace(x[0], x[-1], 500)
        y_fit = gaussian(x_fit, *popt)
        return popt[1], fwhm, x_fit, y_fit
    except Exception:
        return None, None, None, None

# ─────────────────────────────────────────────
# 1. Plot settings
# ─────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 12,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'legend.fontsize': 9.5,
    'figure.dpi': 150,
})

# ─────────────────────────────────────────────
# 2. Load all spectra
# ─────────────────────────────────────────────
meta_pr, ch_pr, en_pr, ct_pr = parse_mca("Preliminary.tsv")
meta_cs, ch_cs, en_cs, ct_cs = parse_mca("cesium.tsv")
meta_co, ch_co, en_co, ct_co = parse_mca("cobalt.tsv")
meta_uk, ch_uk, en_uk, ct_uk = parse_mca("unknown.tsv")

# ─────────────────────────────────────────────
# 3. Cs-137 spectrum
# ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
ax.semilogy(en_cs, np.where(ct_cs > 0, ct_cs, 0.5),
            color='#d62728', linewidth=0.8, label='Cs-137')

# Mark known features
centroid_cs, fwhm_cs, xf, yf = fit_peak(en_cs, ct_cs.astype(float), 662, window_keV=70)
if xf is not None:
    ax.semilogy(xf, yf, 'k--', linewidth=1.2,
                label=f'Photopeak fit: {centroid_cs:.1f} keV\nFWHM = {fwhm_cs:.1f} keV')

ax.axvline(184, color='gray', linestyle=':', linewidth=0.9)
ax.text(185, ax.get_ylim()[1]*0.6, 'Compton\nedge', fontsize=8, color='gray', va='top')
ax.axvline(662, color='navy', linestyle='--', linewidth=0.9, alpha=0.7)
ax.text(665, ct_cs.max()*0.5, '662 keV', fontsize=8, color='navy')

ax.set_xlabel("Energy (keV)")
ax.set_ylabel("Counts (log scale)")
ax.set_title("$^{137}$Cs Gamma-Ray Energy Spectrum (MCA)")
ax.set_xlim(100, 900)
ax.legend()
ax.grid(True, linestyle=':', alpha=0.4)
fig.tight_layout()
fig.savefig("mca_spectrum_cesium.png", dpi=150)
plt.close(fig)
print("Saved mca_spectrum_cesium.png")

# ─────────────────────────────────────────────
# 4. Co-60 spectrum
# ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
ax.semilogy(en_co, np.where(ct_co > 0, ct_co, 0.5),
            color='#2ca02c', linewidth=0.8, label='Co-60')

centroid_1173, fwhm_1173, xf1, yf1 = fit_peak(en_co, ct_co.astype(float), 1173, window_keV=60)
centroid_1332, fwhm_1332, xf2, yf2 = fit_peak(en_co, ct_co.astype(float), 1333, window_keV=60)
if xf1 is not None:
    ax.semilogy(xf1, yf1, 'k--', linewidth=1.2,
                label=f'1173 keV fit: {centroid_1173:.1f} keV  FWHM={fwhm_1173:.1f} keV')
if xf2 is not None:
    ax.semilogy(xf2, yf2, 'r--', linewidth=1.2,
                label=f'1332 keV fit: {centroid_1332:.1f} keV  FWHM={fwhm_1332:.1f} keV')

for ev, label in [(1173, '1173 keV'), (1332, '1332 keV')]:
    ax.axvline(ev, color='navy', linestyle=':', linewidth=0.9, alpha=0.7)
    ax.text(ev + 5, ct_co.max() * 0.5, label, fontsize=8, color='navy')

ax.set_xlabel("Energy (keV)")
ax.set_ylabel("Counts (log scale)")
ax.set_title("$^{60}$Co Gamma-Ray Energy Spectrum (MCA)")
ax.set_xlim(100, 1450)
ax.legend()
ax.grid(True, linestyle=':', alpha=0.4)
fig.tight_layout()
fig.savefig("mca_spectrum_cobalt.png", dpi=150)
plt.close(fig)
print("Saved mca_spectrum_cobalt.png")

# ─────────────────────────────────────────────
# 5. Unknown source spectrum
# ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
ax.semilogy(en_uk, np.where(ct_uk > 0, ct_uk, 0.5),
            color='#9467bd', linewidth=0.8, label='Unknown source')

# Mark prominent peaks
peaks_uk, _ = find_peaks(ct_uk, height=80, distance=20, prominence=40)
for p in peaks_uk:
    ax.axvline(en_uk[p], color='darkorange', linestyle='--', linewidth=0.9, alpha=0.75)
    ax.text(en_uk[p] + 4, ct_uk[p] * 1.5,
            f'{en_uk[p]:.0f} keV', fontsize=8, color='darkorange', rotation=90, va='bottom')

ax.set_xlabel("Energy (keV)")
ax.set_ylabel("Counts (log scale)")
ax.set_title("Unknown Source Gamma-Ray Energy Spectrum (MCA)")
ax.set_xlim(100, 900)
ax.legend()
ax.grid(True, linestyle=':', alpha=0.4)
fig.tight_layout()
fig.savefig("mca_spectrum_unknown.png", dpi=150)
plt.close(fig)
print("Saved mca_spectrum_unknown.png")

# ─────────────────────────────────────────────
# 6. Preliminary (background/combined) spectrum
# ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
ax.semilogy(en_pr, np.where(ct_pr > 0, ct_pr, 0.5),
            color='#8c564b', linewidth=0.8, label='Preliminary spectrum')
peaks_pr, _ = find_peaks(ct_pr, height=500, distance=20, prominence=200)
for p in peaks_pr[:6]:  # label top 6 only
    ax.axvline(en_pr[p], color='steelblue', linestyle='--', linewidth=0.8, alpha=0.7)
    ax.text(en_pr[p] + 4, ct_pr[p] * 1.5,
            f'{en_pr[p]:.0f} keV', fontsize=7.5, color='steelblue', rotation=90, va='bottom')
ax.set_xlabel("Energy (keV)")
ax.set_ylabel("Counts (log scale)")
ax.set_title("Preliminary Spectrum (MCA)")
ax.set_xlim(100, 1000)
ax.legend()
ax.grid(True, linestyle=':', alpha=0.4)
fig.tight_layout()
fig.savefig("mca_spectrum_preliminary.png", dpi=150)
plt.close(fig)
print("Saved mca_spectrum_preliminary.png")

# ─────────────────────────────────────────────
# 7. Energy calibration plot
# ─────────────────────────────────────────────
# Calibration from file header: channels 618, 915, 992 → 662, 1173, 1333 keV
cal_ch = np.array([618, 915, 992])
cal_en = np.array([662.0, 1173.0, 1333.0])
labels_cal = ['Cs-137 (662)', 'Co-60 (1173)', 'Co-60 (1333)']

# Linear fit: E = a*ch + b
coeffs = np.polyfit(cal_ch, cal_en, 1)
a_fit, b_fit = coeffs
ch_line = np.linspace(500, 1050, 300)
en_line = np.polyval(coeffs, ch_line)

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(cal_ch, cal_en, color='crimson', s=70, zorder=5, label='Calibration points')
for i, lbl in enumerate(labels_cal):
    ax.annotate(lbl, (cal_ch[i], cal_en[i]),
                textcoords='offset points', xytext=(8, -4), fontsize=8.5)
ax.plot(ch_line, en_line, 'b-', linewidth=1.4,
        label=f'Linear fit: E = {a_fit:.4f}·Ch + {b_fit:.2f}')
ax.set_xlabel("MCA Channel Number")
ax.set_ylabel("Energy (keV)")
ax.set_title("MCA Energy Calibration")
ax.legend()
ax.grid(True, linestyle=':', alpha=0.4)
# R² 
ss_res = np.sum((cal_en - np.polyval(coeffs, cal_ch))**2)
ss_tot = np.sum((cal_en - cal_en.mean())**2)
r2 = 1 - ss_res / ss_tot
ax.text(0.05, 0.92, f'$R^2 = {r2:.6f}$', transform=ax.transAxes, fontsize=10)
fig.tight_layout()
fig.savefig("mca_calibration.png", dpi=150)
plt.close(fig)
print("Saved mca_calibration.png")
print(f"\nCalibration: E = {a_fit:.5f} * Ch + ({b_fit:.4f}),  R² = {r2:.8f}")

# ─────────────────────────────────────────────
# 8. Energy resolution summary printout
# ─────────────────────────────────────────────
print("\n--- MCA Peak Analysis ---")
print(f"Cs-137 @ 662 keV:  centroid = {centroid_cs:.1f} keV, FWHM = {fwhm_cs:.1f} keV, "
      f"Resolution = {100*fwhm_cs/centroid_cs:.1f}%")
if centroid_1173:
    print(f"Co-60  @ 1173 keV: centroid = {centroid_1173:.1f} keV, FWHM = {fwhm_1173:.1f} keV, "
          f"Resolution = {100*fwhm_1173/centroid_1173:.1f}%")
if centroid_1332:
    print(f"Co-60  @ 1332 keV: centroid = {centroid_1332:.1f} keV, FWHM = {fwhm_1332:.1f} keV, "
          f"Resolution = {100*fwhm_1332/centroid_1332:.1f}%")