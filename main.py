"""
RF Environment Emulation — Main Runner
=======================================
Python implementation of:
    Magalhaes, G. (2025). Radio Frequency Environment Emulation:
    Software-Defined Radio-Based Design and Implementation.
    MS Thesis, Electrical Engineering, University of Massachusetts Dartmouth.
    DOI: 10.62791/20456

This script simulates ALL 5 modulation schemes described in Chapters 3 and 4
of the thesis using pure Python (NumPy + SciPy), replacing the MATLAB + USRP
X300 hardware stack with software simulation.

Mapping: MATLAB Toolbox         → Python Library
         ─────────────────────────────────────────
         comm.AMModulator        → Custom (Eq. 3.3)
         comm.FMModulator        → Custom (Eq. 3.4 / 3.5)
         comm.BPSKModulator      → Custom (Eq. 3.9)
         comm.OFDMModulator      → numpy.fft.ifft (Eq. 3.14)
         ADS-B PPM encoder       → Custom pulse generator (Eq. 3.18)
         envelope detection      → scipy.signal.hilbert
         dsp.CICDecimator        → scipy.signal.resample_poly
         comm.FMDemodulator      → FM Discriminator (phase diff)
         DSP System Toolbox      → numpy + scipy.signal

Usage:
    python main.py
"""

import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

from am_module   import run_am_simulation, FS as AM_FS, FC as AM_FC, FM as AM_FM, MU
from fm_module   import run_fm_simulation, FS as FM_FS, FC as FM_FC, FM as FM_FM, \
                        DELTA_F, BETA, BW_CARSON
from bpsk_module import run_bpsk_simulation, FS as BPSK_FS, SYMBOL_RATE
from ofdm_module import run_ofdm_simulation, N_FFT, N_CP, N_ACTIVE, DF
from adsb_module import run_adsb_simulation, FS as ADSB_FS


# ─────────────────────────────────────────────────────────────
#  COMPARATIVE ANALYSIS  (Thesis Section 4.7)
# ─────────────────────────────────────────────────────────────

def plot_comparative_analysis():
    """
    Comparative analysis matching Thesis Section 4.7.
    Compares all 5 modulation schemes across key performance metrics.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(
        "Comparative Analysis: All 5 Schemes  (Thesis §4.7)\n"
        "Magalhaes (2025) — RF Environment Emulation",
        fontsize=13, fontweight='bold'
    )

    # ── 1. Signal Performance Characteristics
    ax1 = axes[0]
    categories = ['Bandwidth\nEfficiency', 'Noise\nImmunity', 'Power\nEfficiency',
                  'Impl.\nComplexity', 'Demod\nSimplicity']
    scores = {
        'AM':        [5, 2, 4, 1, 5],
        'FM':        [2, 5, 3, 3, 3],
        'BPSK':      [3, 4, 4, 2, 3],
        'OFDM-QPSK': [5, 4, 3, 5, 1],
    }
    colors = ['steelblue', 'darkorange', 'tomato', 'mediumpurple']
    x = np.arange(len(categories))
    n, width = len(scores), 0.18
    for i, (label, vals) in enumerate(scores.items()):
        offset = (i - n/2 + 0.5) * width
        bars = ax1.bar(x + offset, vals, width, label=label,
                       color=colors[i], alpha=0.85, edgecolor='white')
        for bar in bars:
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                     str(int(bar.get_height())), ha='center', fontsize=7, fontweight='bold')
    ax1.set_title("Signal Performance Characteristics\n(1=Worst, 5=Best)", fontsize=10)
    ax1.set_xticks(x); ax1.set_xticklabels(categories, fontsize=8)
    ax1.set_ylim(0, 7); ax1.set_ylabel("Score (1-5)")
    ax1.legend(fontsize=8); ax1.grid(axis='y', alpha=0.3)

    # ── 2. SNR vs Correlation
    ax2 = axes[1]
    snr_range = np.arange(0, 35, 2.5)
    from am_module import transmitter as am_tx, receiver as am_rx
    from fm_module import transmitter as fm_tx, receiver as fm_rx

    t, msg_am, mod_am, _ = am_tx()
    am_corrs = [max(0, np.corrcoef(msg_am, am_rx(mod_am, snr_db=snr)[3])[0,1]) for snr in snr_range]

    t_a, audio, t_bb, msg_up, fm_sig = fm_tx()
    fm_corrs = []
    for snr in snr_range:
        _, _, _, d_48k = fm_rx(fm_sig, snr_db=snr)
        N = min(len(audio), len(d_48k))
        fm_corrs.append(max(0, np.corrcoef(audio[:N], d_48k[:N])[0,1]))

    ax2.plot(snr_range, am_corrs, 'o-', color='steelblue',  lw=2, label='AM',   markersize=5)
    ax2.plot(snr_range, fm_corrs, 's-', color='darkorange', lw=2, label='FM',   markersize=5)
    ax2.set_title("Noise Immunity: SNR vs Correlation\n(Thesis §4.7.1 — Analog Schemes)", fontsize=10)
    ax2.set_xlabel("Channel SNR (dB)"); ax2.set_ylabel("Correlation")
    ax2.set_ylim(0, 1.05)
    ax2.axhline(0.95, color='green', lw=0.8, linestyle='--', alpha=0.6, label='0.95 threshold')
    ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)

    # ── 3. Bandwidth Comparison — all 4 schemes with known BW
    ax3 = axes[2]
    labels  = ['AM', 'FM', 'BPSK', 'OFDM-QPSK']
    bw_vals = [
        2 * AM_FM / 1e3,
        BW_CARSON / 1e3,
        SYMBOL_RATE / 1e3,
        N_ACTIVE * DF / 1e3,
    ]
    bar_colors = ['steelblue', 'darkorange', 'tomato', 'mediumpurple']
    bars = ax3.bar(labels, bw_vals, color=bar_colors, alpha=0.85, edgecolor='white', width=0.5)
    for bar, val in zip(bars, bw_vals):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                 f'{val:.0f} kHz', ha='center', fontsize=9, fontweight='bold')
    ax3.set_title("Bandwidth Comparison — All Schemes\n(Thesis §4.7.1)", fontsize=10)
    ax3.set_ylabel("Bandwidth (kHz)")
    ax3.set_ylim(0, max(bw_vals) * 1.25)
    ax3.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    return fig


def print_summary_table():
    """Print a clean parameter comparison table for all 5 schemes (Thesis §4.7)."""
    print("\n" + "=" * 95)
    print("  COMPARATIVE ANALYSIS SUMMARY  (Thesis §4.7)")
    print("=" * 95)
    print(f"{'Parameter':<26} {'AM':<16} {'FM':<16} {'BPSK':<16} {'OFDM-QPSK':<16} {'ADS-B':<10}")
    print("-" * 95)
    print(f"{'Sample Rate':<26} {'1 MSPS':<16} {'1 MSPS':<16} {'2 MSPS':<16} {'3.84 MSPS':<16} {'20 MSPS':<10}")
    print(f"{'Carrier (SW)':<26} {'50 kHz':<16} {'200 kHz':<16} {'100 kHz':<16} {'500 kHz':<16} {'300 kHz':<10}")
    print(f"{'Carrier (HW)':<26} {'2.4 GHz':<16} {'1.4 GHz':<16} {'3.4 GHz':<16} {'—':<16} {'1.4 GHz':<10}")
    print(f"{'Modulation Index':<26} {f'µ = {MU:.1f}':<16} {f'β = {BETA:.0f}':<16} {'—':<16} {'QPSK':<16} {'PPM':<10}")
    print(f"{'Bandwidth':<26} {'2 kHz':<16} {'152 kHz':<16} {'500 kHz':<16} {'2.16 MHz':<16} {'—':<10}")
    print(f"{'Noise Immunity':<26} {'Poor':<16} {'Superior':<16} {'Good':<16} {'Good':<16} {'—':<10}")
    print(f"{'Spectral Efficiency':<26} {'High':<16} {'Low':<16} {'Moderate':<16} {'Highest':<16} {'—':<10}")
    print(f"{'Constant Envelope':<26} {'No':<16} {'Yes':<16} {'No':<16} {'No':<16} {'Yes':<10}")
    print(f"{'Demodulation':<26} {'Envelope Det.':<16} {'FM Discrim.':<16} {'Coherent':<16} {'FFT+Equalize':<16} {'TX only':<10}")
    print(f"{'Thesis Equation':<26} {'Eq. 3.3':<16} {'Eq. 3.4/3.5':<16} {'Eq. 3.9':<16} {'Eq. 3.14/3.15':<16} {'Eq. 3.17':<10}")
    print("=" * 95)
    print()


# ─────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────

def main():
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║   RF Environment Emulation — Python Simulation          ║")
    print("║   Based on: Magalhaes (2025), UMass Dartmouth           ║")
    print("║   All 5 Modulation Schemes                              ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    # ── 1. AM
    print(">>> Running AM Simulation...")
    fig_am, *_ = run_am_simulation(verbose=True)
    fig_am.savefig("am_results.png", dpi=150, bbox_inches='tight')
    print("    Saved: am_results.png\n")

    # ── 2. FM
    print(">>> Running FM Simulation...")
    fig_fm, *_ = run_fm_simulation(verbose=True)
    fig_fm.savefig("fm_results.png", dpi=150, bbox_inches='tight')
    print("    Saved: fm_results.png\n")

    # ── 3. BPSK
    print(">>> Running BPSK Simulation (GPS Coordinates)...")
    fig_bpsk, _ = run_bpsk_simulation(verbose=True)
    fig_bpsk.savefig("bpsk_results.png", dpi=150, bbox_inches='tight')
    print("    Saved: bpsk_results.png\n")

    # ── 4. OFDM-QPSK
    print(">>> Running OFDM-QPSK Simulation...")
    fig_ofdm, _ = run_ofdm_simulation(verbose=True)
    fig_ofdm.savefig("ofdm_results.png", dpi=150, bbox_inches='tight')
    print("    Saved: ofdm_results.png\n")

    # ── 5. ADS-B (TX only — matches thesis §4.5.2)
    print(">>> Running ADS-B Simulation (TX only — matches thesis §4.5.2)...")
    fig_adsb, _ = run_adsb_simulation(verbose=True)
    fig_adsb.savefig("adsb_results.png", dpi=150, bbox_inches='tight')
    print("    Saved: adsb_results.png\n")

    # ── 6. Comparative Analysis
    print(">>> Running Comparative Analysis (Thesis §4.7)...")
    print_summary_table()
    fig_cmp = plot_comparative_analysis()
    fig_cmp.savefig("comparative_analysis.png", dpi=150, bbox_inches='tight')
    print("    Saved: comparative_analysis.png\n")

    print("✓ All 5 simulations complete. 6 PNG files generated:")
    for name in ["am_results.png", "fm_results.png", "bpsk_results.png",
                 "ofdm_results.png", "adsb_results.png", "comparative_analysis.png"]:
        print(f"    {name}")
    print()

    plt.show()


if __name__ == "__main__":
    main()
