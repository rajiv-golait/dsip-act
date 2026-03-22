"""
OFDM-QPSK Module
================
Based on: Magalhaes (2025), Thesis §3.5 & §4.4

Parameters (Thesis §3.5.2):
    - FFT Size        : 128
    - Cyclic Prefix   : 32 samples (25% of 128)
    - Active Subcarriers: 72 of 128
    - Subcarrier Spacing: 30 kHz
    - Symbol Duration : 33.3 µs (1/30kHz)
    - Pilot: every 9th subcarrier

Equations:
    Eq 3.12: s(t) = Σ Xk * e^(j2πk∆f*t)       [OFDM signal]
    Eq 3.14: xn = (1/N) Σ Xk * e^(j2πkn/N)    [IFFT implementation]
    Eq 3.15: QPSK mapping (4 points at 45°, 135°, 225°, 315°)
    Eq 3.16: Cyclic prefix insertion

QPSK Constellation:
    00 → (1+j)/√2    01 → (-1+j)/√2
    11 → (-1-j)/√2   10 → (1-j)/√2
"""

import numpy as np
from scipy import signal

# ─── Parameters ───────────────────────────────────────────────
N_FFT      = 128        # FFT size
N_CP       = 32         # Cyclic prefix length (25% of N_FFT)
N_ACTIVE   = 72         # Active subcarriers
PILOT_STEP = 9          # Pilot every 9th subcarrier
DF         = 30_000     # Subcarrier spacing: 30 kHz
FS         = N_FFT * DF # Sample rate = 128 * 30k = 3.84 MHz
FC         = 500_000    # Baseband carrier: 500 kHz

# QPSK constellation (Eq 3.15) — normalized to unit amplitude
QPSK_MAP = {
    (0, 0): ( 1+1j) / np.sqrt(2),
    (0, 1): (-1+1j) / np.sqrt(2),
    (1, 1): (-1-1j) / np.sqrt(2),
    (1, 0): ( 1-1j) / np.sqrt(2),
}
QPSK_DEMAP = {v: k for k, v in QPSK_MAP.items()}


def qpsk_map(bits):
    """Map pairs of bits → QPSK complex symbols (Eq 3.15)."""
    symbols = []
    for i in range(0, len(bits)-1, 2):
        symbols.append(QPSK_MAP[(bits[i], bits[i+1])])
    return np.array(symbols)


def qpsk_demap(symbols):
    """Demap QPSK symbols → bits (minimum distance decision)."""
    constellation = np.array(list(QPSK_MAP.values()))
    bits = []
    for s in symbols:
        dists  = np.abs(constellation - s)
        idx    = np.argmin(dists)
        b1, b2 = list(QPSK_MAP.keys())[idx]
        bits.extend([b1, b2])
    return bits


def generate_pilot_mask(n_fft=N_FFT, n_active=N_ACTIVE, pilot_step=PILOT_STEP):
    """
    Create subcarrier assignment: active data, pilot, guard.
    Center N_ACTIVE subcarriers around DC; every pilot_step-th is pilot.
    """
    mask     = np.zeros(n_fft, dtype=int)   # 0=guard, 1=data, 2=pilot
    start    = (n_fft - n_active) // 2
    for i in range(n_active):
        idx = start + i
        if i % pilot_step == 0:
            mask[idx] = 2   # pilot
        else:
            mask[idx] = 1   # data
    return mask


def ofdm_modulate(data_bits):
    """
    OFDM-QPSK Transmitter.
    Steps:
    1. QPSK map data bits → complex symbols
    2. Assign to active subcarriers (pilots = 1+0j)
    3. IFFT (Eq 3.14)
    4. Add cyclic prefix (Eq 3.16)
    5. Upconvert to baseband carrier

    Returns one OFDM symbol (with CP).
    """
    mask        = generate_pilot_mask()
    data_slots  = int(np.sum(mask == 1))      # Number of data subcarriers
    n_bits_needed = data_slots * 2             # 2 bits per QPSK symbol

    # Pad or trim bits
    bits = list(data_bits)
    if len(bits) < n_bits_needed:
        bits += [0] * (n_bits_needed - len(bits))
    bits = bits[:n_bits_needed]

    # Step 1: QPSK map
    data_symbols = qpsk_map(bits)

    # Step 2: Assign to frequency bins
    freq_domain = np.zeros(N_FFT, dtype=complex)
    d_idx = 0
    for k in range(N_FFT):
        if mask[k] == 1:                    # Data subcarrier
            freq_domain[k] = data_symbols[d_idx]
            d_idx += 1
        elif mask[k] == 2:                  # Pilot
            freq_domain[k] = 1.0 + 0j

    # Step 3: IFFT (Eq 3.14) — convert frequency → time domain
    time_sym = np.fft.ifft(freq_domain)

    # Step 4: Cyclic prefix — copy last N_CP samples to front (Eq 3.16)
    cp       = time_sym[-N_CP:]
    ofdm_sym = np.concatenate([cp, time_sym])

    # Step 5: Upconvert to baseband carrier
    N   = len(ofdm_sym)
    t   = np.arange(N) / FS
    bb  = np.real(ofdm_sym) * np.cos(2 * np.pi * FC * t) - \
          np.imag(ofdm_sym) * np.sin(2 * np.pi * FC * t)

    return bb, ofdm_sym, freq_domain, mask, bits


def ofdm_demodulate(received_bb, mask):
    """
    OFDM-QPSK Receiver.
    Steps:
    1. Downconvert from carrier
    2. Remove cyclic prefix
    3. FFT
    4. Extract data subcarriers
    5. QPSK demap → bits
    """
    N_sym = N_FFT + N_CP
    N     = len(received_bb)
    t     = np.arange(N_sym) / FS if N >= N_sym else np.arange(N) / FS

    # Step 1: Downconvert (baseband)
    cos_ref = np.cos(2 * np.pi * FC * np.arange(N_sym) / FS)
    sin_ref = np.sin(2 * np.pi * FC * np.arange(N_sym) / FS)
    i_branch = received_bb[:N_sym] * cos_ref
    q_branch = received_bb[:N_sym] * (-sin_ref)
    bb_complex = i_branch + 1j * q_branch

    # Step 2: Remove CP
    sym_no_cp = bb_complex[N_CP: N_CP + N_FFT]

    # Step 3: FFT
    freq_rx = np.fft.fft(sym_no_cp)

    # Step 4: Pilot-based channel estimation & equalization
    # For each pilot: H = received / pilot (1+0j)
    pilot_indices = np.where(mask == 2)[0]
    data_indices  = np.where(mask == 1)[0]

    # Simple equalization: assume flat channel (interpolate from pilots)
    H = np.ones(N_FFT, dtype=complex)
    for p in pilot_indices:
        H[p] = freq_rx[p] / 1.0   # pilot value = 1

    # Step 5: Extract data subcarriers
    data_rx = freq_rx[data_indices] / H[data_indices]

    # Step 6: QPSK demap
    bits_rx = qpsk_demap(data_rx)
    return bits_rx, freq_rx, data_rx


def add_noise(sig, snr_db=25):
    pw    = np.mean(sig**2)
    noise = np.random.normal(0, np.sqrt(pw / 10**(snr_db/10)), len(sig))
    return sig + noise


def run_ofdm_simulation(verbose=True):
    np.random.seed(42)

    # Random payload bits
    n_data_subcarriers = int(np.sum(generate_pilot_mask() == 1))
    n_payload_bits     = n_data_subcarriers * 2
    data_bits          = np.random.randint(0, 2, n_payload_bits).tolist()

    if verbose:
        print("=" * 60)
        print("  OFDM-QPSK Simulation")
        print("=" * 60)
        print(f"  FFT Size          : {N_FFT}")
        print(f"  Cyclic Prefix     : {N_CP} samples ({N_CP/N_FFT*100:.0f}%)")
        print(f"  Active Subcarriers: {N_ACTIVE}")
        print(f"  Data Subcarriers  : {n_data_subcarriers}")
        print(f"  Subcarrier Spacing: {DF/1e3:.0f} kHz")
        print(f"  Sample Rate       : {FS/1e6:.2f} MSPS")
        print(f"  Payload bits      : {n_payload_bits}")
        print("-" * 60)

    tx_bb, ofdm_sym, freq_tx, mask, bits_used = ofdm_modulate(data_bits)
    received   = add_noise(tx_bb, snr_db=25)
    bits_rx, freq_rx, data_rx = ofdm_demodulate(received, mask)

    # BER
    n = min(len(bits_used), len(bits_rx))
    errors = sum(b1 != b2 for b1, b2 in zip(bits_used[:n], bits_rx[:n]))
    ber    = errors / n

    if verbose:
        print(f"  [RX] BER    : {ber:.4f}  ({errors}/{n} errors)")
        print(f"  [RX] Carson BW estimate: {N_ACTIVE * DF / 1e3:.0f} kHz")
        print("=" * 60)

    results = {
        "ber": ber,
        "n_data_subcarriers": n_data_subcarriers,
        "n_payload_bits": n_payload_bits,
        "tx_signal": tx_bb.tolist(),
        "freq_tx": np.abs(freq_tx).tolist(),
        "freq_rx": np.abs(freq_rx).tolist(),
        "mask": mask.tolist(),
        "data_rx_real": np.real(data_rx).tolist(),
        "data_rx_imag": np.imag(data_rx).tolist(),
    }
    return results

def plot_ofdm_results(tx_bb, freq_tx, freq_rx, mask, data_rx, ber, n_payload_bits, n_data_sc):
    """Plot OFDM-QPSK results matching thesis §4.4."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    fig.suptitle(
        "OFDM-QPSK Simulation Results\n"
        "Magalhaes (2025) — RF Environment Emulation, UMass Dartmouth",
        fontsize=13, fontweight='bold'
    )

    # ── 1: TX time-domain signal
    axes[0,0].plot(np.real(tx_bb[:N_FFT+N_CP]), color='mediumpurple', lw=1.0)
    axes[0,0].set_title(f"OFDM TX Signal — One Symbol\n[IFFT output + CP={N_CP} samples  Eq. 3.14]", fontsize=9)
    axes[0,0].set_xlabel("Sample index"); axes[0,0].set_ylabel("Amplitude")
    axes[0,0].axvline(N_CP, color='red', lw=0.8, linestyle='--', label=f'CP end (n={N_CP})')
    axes[0,0].legend(fontsize=8); axes[0,0].grid(True, alpha=0.3)

    # ── 2: Subcarrier allocation
    sc_idx = np.arange(N_FFT)
    colors_sc = ['#c77dff' if m==1 else '#ffdd57' if m==2 else '#cccccc33' for m in mask]
    axes[0,1].bar(sc_idx, np.abs(freq_tx), color=colors_sc, width=1.0)
    axes[0,1].set_title(f"TX Frequency Domain — Subcarrier Allocation\n[{N_ACTIVE} active / {N_FFT} total  |  ■ Data  ■ Pilot  ■ Guard]", fontsize=9)
    axes[0,1].set_xlabel("Subcarrier index"); axes[0,1].set_ylabel("|X_k|")
    axes[0,1].grid(True, alpha=0.2)
    from matplotlib.patches import Patch
    axes[0,1].legend(handles=[
        Patch(color='#c77dff', label='Data'),
        Patch(color='#ffdd57', label='Pilot'),
        Patch(color='gray', label='Guard')], fontsize=8)

    # ── 3: Received frequency domain
    axes[0,2].bar(sc_idx, np.abs(freq_rx), color='steelblue', width=1.0, alpha=0.7)
    axes[0,2].set_title("RX Frequency Domain (after FFT)\n[Before equalization]", fontsize=9)
    axes[0,2].set_xlabel("Subcarrier index"); axes[0,2].set_ylabel("|Y_k|")
    axes[0,2].grid(True, alpha=0.2)

    # ── 4: QPSK constellation
    axes[1,0].scatter(np.real(data_rx), np.imag(data_rx),
                      color='mediumpurple', alpha=0.6, s=20, label='RX symbols')
    ideal = [(1+1j)/np.sqrt(2), (-1+1j)/np.sqrt(2), (-1-1j)/np.sqrt(2), (1-1j)/np.sqrt(2)]
    axes[1,0].scatter([c.real for c in ideal], [c.imag for c in ideal],
                      color='red', s=100, marker='x', linewidths=2, label='Ideal')
    axes[1,0].set_title("QPSK Constellation Diagram (RX)\n[Eq. 3.15 — 4 points at ±45°, ±135°]", fontsize=9)
    axes[1,0].set_xlabel("In-Phase (I)"); axes[1,0].set_ylabel("Quadrature (Q)")
    axes[1,0].axhline(0, color='k', lw=0.5); axes[1,0].axvline(0, color='k', lw=0.5)
    axes[1,0].set_xlim(-1.8, 1.8); axes[1,0].set_ylim(-1.8, 1.8)
    axes[1,0].legend(fontsize=8); axes[1,0].grid(True, alpha=0.3)

    # ── 5: Cyclic prefix diagram
    ax5 = axes[1,1]
    ax5.axis('off')
    ax5.set_title("Cyclic Prefix Structure (Thesis §3.5.2  Eq. 3.16)", fontsize=9)
    # Draw CP + symbol
    ax5.add_patch(plt.Rectangle((0.0, 0.4), 0.2, 0.3, fc='#e07b54', ec='white', lw=2))
    ax5.add_patch(plt.Rectangle((0.2, 0.4), 0.8, 0.3, fc='#6abf69', ec='white', lw=2))
    ax5.add_patch(plt.Rectangle((0.0, 0.15), 0.2, 0.15, fc='#e07b5488', ec='white', lw=1, linestyle='--'))
    ax5.annotate('', xy=(0.05, 0.38), xytext=(0.95, 0.32),
                 arrowprops=dict(arrowstyle='<->', color='gray', lw=1.2))
    ax5.text(0.10, 0.55, f'CP\n{N_CP}', ha='center', va='center', fontsize=9, fontweight='bold', color='white')
    ax5.text(0.60, 0.55, f'OFDM Symbol\n{N_FFT} samples', ha='center', va='center', fontsize=9, fontweight='bold', color='white')
    ax5.text(0.10, 0.22, f'Copy of\nlast {N_CP}', ha='center', va='center', fontsize=7.5, color='#e07b54')
    ax5.text(0.50, 0.30, f'Total symbol = {N_FFT+N_CP} samples', ha='center', fontsize=8, color='gray')
    ax5.set_xlim(0,1); ax5.set_ylim(0,1)

    # ── 6: Summary
    ax6 = axes[1,2]
    ax6.axis('off')
    summary = (
        f"OFDM-QPSK Results (Thesis §4.4)\n"
        f"{'─'*34}\n"
        f"FFT Size     : {N_FFT}\n"
        f"Cyclic Prefix: {N_CP} samples ({N_CP/N_FFT*100:.0f}%)\n"
        f"Active SC    : {N_ACTIVE} / {N_FFT}\n"
        f"Data SC      : {n_data_sc}\n"
        f"Pilot SC     : {N_ACTIVE - n_data_sc} (every 9th)\n"
        f"SC Spacing   : {DF/1e3:.0f} kHz\n"
        f"Sample Rate  : {FS/1e6:.2f} MSPS\n"
        f"Payload bits : {n_payload_bits}\n"
        f"{'─'*34}\n"
        f"BER          : {ber:.4f}\n"
        f"BW (active)  : {N_ACTIVE*DF/1e3:.0f} kHz\n"
        f"Eq.          : Thesis Eq. 3.12–3.16"
    )
    ax6.text(0.05, 0.95, summary, transform=ax6.transAxes,
             fontsize=9, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='#f3e5f5', alpha=0.8))

    plt.tight_layout()
    return fig


def run_ofdm_simulation(verbose=True):
    np.random.seed(42)
    n_data_subcarriers = int(np.sum(generate_pilot_mask() == 1))
    n_payload_bits     = n_data_subcarriers * 2
    data_bits          = np.random.randint(0, 2, n_payload_bits).tolist()

    if verbose:
        print("=" * 60)
        print("  OFDM-QPSK Simulation")
        print("=" * 60)
        print(f"  FFT Size          : {N_FFT}")
        print(f"  Cyclic Prefix     : {N_CP} samples ({N_CP/N_FFT*100:.0f}%)")
        print(f"  Active Subcarriers: {N_ACTIVE}")
        print(f"  Data Subcarriers  : {n_data_subcarriers}")
        print(f"  Subcarrier Spacing: {DF/1e3:.0f} kHz")
        print(f"  Sample Rate       : {FS/1e6:.2f} MSPS")
        print(f"  Payload bits      : {n_payload_bits}")
        print("-" * 60)

    tx_bb, ofdm_sym, freq_tx, mask, bits_used = ofdm_modulate(data_bits)
    received   = add_noise(tx_bb, snr_db=25)
    bits_rx, freq_rx, data_rx = ofdm_demodulate(received, mask)

    n = min(len(bits_used), len(bits_rx))
    errors = sum(b1 != b2 for b1, b2 in zip(bits_used[:n], bits_rx[:n]))
    ber    = errors / n

    if verbose:
        print(f"  [RX] BER    : {ber:.4f}  ({errors}/{n} errors)")
        print(f"  [RX] Active BW : {N_ACTIVE * DF / 1e3:.0f} kHz")
        print("=" * 60)

    fig = plot_ofdm_results(tx_bb, freq_tx, freq_rx, mask, data_rx,
                            ber, n_payload_bits, n_data_subcarriers)

    results = {
        "ber": ber,
        "n_data_subcarriers": n_data_subcarriers,
        "n_payload_bits": n_payload_bits,
        "tx_signal": tx_bb.tolist(),
        "freq_tx": np.abs(freq_tx).tolist(),
        "freq_rx": np.abs(freq_rx).tolist(),
        "mask": mask.tolist(),
        "data_rx_real": np.real(data_rx).tolist(),
        "data_rx_imag": np.imag(data_rx).tolist(),
    }
    return fig, results
