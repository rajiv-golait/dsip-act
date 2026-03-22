"""
BPSK Module — Binary Phase-Shift Keying (GPS Coordinates)
==========================================================
Based on: Magalhaes (2025), Thesis §3.4 & §4.3

Parameters (Thesis §3.4.4):
    - Symbol Rate    : 250 kHz
    - Samples/Symbol : 8  → Sample Rate = 2 MSPS
    - Carrier Freq   : 100 kHz (SW) → 3.4 GHz (USRP HW)
    - Pulse Shaping  : Rectangular
    - Data           : GPS latitude/longitude (32-bit IEEE float each)
    - Frame          : 16-bit preamble + 64-bit data

Equations:
    Eq 3.9:  s_BPSK(t) = Ac * d'(t) * cos(2π*fc*t)
             where d'(t) = +1 for bit=1, -1 for bit=0

Demodulation:
    - Costas loop (carrier recovery) → simplified as coherent detection
    - Correlation-based symbol timing recovery
"""

import numpy as np
from scipy import signal
import struct

# ─── Parameters ───────────────────────────────────────────────
FS          = 2_000_000   # 2 MSPS
FC          = 100_000     # 100 kHz baseband carrier
SYMBOL_RATE = 250_000     # 250 kHz
SPS         = FS // SYMBOL_RATE   # Samples per symbol = 8
PREAMBLE    = [1,0,1,1,0,0,0,1,1,0,1,1,0,0,0,1]  # 16-bit sync preamble


def float_to_bits(val):
    """Pack IEEE 754 float → 32 bits."""
    packed = struct.pack('>f', val)
    bits   = []
    for byte in packed:
        for i in range(7, -1, -1):
            bits.append((byte >> i) & 1)
    return bits


def bits_to_float(bits):
    """Unpack 32 bits → IEEE 754 float."""
    if len(bits) < 32:
        bits = bits + [0] * (32 - len(bits))
    byte_vals = []
    for i in range(0, 32, 8):
        b = 0
        for j in range(8):
            b = (b << 1) | int(round(bits[i+j]))
        byte_vals.append(b)
    return struct.unpack('>f', bytes(byte_vals))[0]


def encode_gps(lat=19.0760, lon=72.8777):
    """
    Encode GPS coordinates as bitstream (Thesis §3.4.2):
    16-bit preamble + 32-bit lat + 32-bit lon = 80 bits total
    """
    lat_bits = float_to_bits(lat)
    lon_bits = float_to_bits(lon)
    return PREAMBLE + lat_bits + lon_bits


def bpsk_modulate(bits, fc=FC, fs=FS, sps=SPS):
    """
    BPSK Modulation — Eq 3.9: s(t) = d'(t) * cos(2π*fc*t)
    d'(t): bit=1 → +1,  bit=0 → -1  (bipolar NRZ)
    Each bit repeated 'sps' times (rectangular pulse shaping).
    """
    d_prime  = np.array([1 if b == 1 else -1 for b in bits])
    d_shaped = np.repeat(d_prime, sps)          # Rectangular pulse shaping
    N = len(d_shaped)
    t = np.arange(N) / fs
    carrier  = np.cos(2 * np.pi * fc * t)
    return t, d_shaped * carrier, d_shaped


def transmitter(lat=19.0760, lon=72.8777):
    bits     = encode_gps(lat, lon)
    t, s, d  = bpsk_modulate(bits)
    return t, s, d, bits


# ─── Receiver ─────────────────────────────────────────────────

def add_noise(sig, snr_db=20):
    pw = np.mean(sig**2)
    noise = np.random.normal(0, np.sqrt(pw / 10**(snr_db/10)), len(sig))
    return sig + noise


def bpsk_demodulate(received, fc=FC, fs=FS, sps=SPS, n_bits=80):
    """
    Coherent BPSK demodulation:
    1. Multiply by carrier (mix down)
    2. Integrate over symbol period (matched filter)
    3. Decision: >0 → 1, <0 → 0
    """
    N = len(received)
    t = np.arange(N) / fs

    # Step 1: Mix down to baseband
    mixed = received * np.cos(2 * np.pi * fc * t)

    # Step 2: Matched filter (integrate & dump over each symbol)
    bits_out = []
    for i in range(n_bits):
        start = i * sps
        end   = start + sps
        if end > N:
            break
        integral = np.sum(mixed[start:end])
        bits_out.append(1 if integral > 0 else 0)

    return bits_out


def decode_gps(bits):
    """Decode GPS from bitstream (skip 16-bit preamble)."""
    if len(bits) < 80:
        return None, None
    lat = bits_to_float(bits[16:48])
    lon = bits_to_float(bits[48:80])
    return lat, lon


def receiver(transmitted, snr_db=20):
    received   = add_noise(transmitted, snr_db)
    bits_rx    = bpsk_demodulate(received)
    lat_rx, lon_rx = decode_gps(bits_rx)
    return received, bits_rx, lat_rx, lon_rx


def compute_ber(bits_tx, bits_rx):
    n = min(len(bits_tx), len(bits_rx))
    errors = sum(b1 != b2 for b1, b2 in zip(bits_tx[:n], bits_rx[:n]))
    return errors / n


def plot_bpsk_results(t, s, received, bits_tx, bits_rx, lat_tx, lon_tx, lat_rx, lon_rx, ber):
    """Plot BPSK TX/RX signals, bit comparison, BER — matching thesis §4.3."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    fig.suptitle(
        "BPSK Simulation Results — GPS Coordinate Transmission\n"
        "Magalhaes (2025) — RF Environment Emulation, UMass Dartmouth",
        fontsize=13, fontweight='bold'
    )

    # Show first 16 symbols (128 samples) for clarity
    N_show = min(320, len(t))
    t_us   = t[:N_show] * 1e6

    # ── Fig 1: TX BPSK signal
    axes[0,0].plot(t_us, s[:N_show], color='tomato', lw=1.0)
    axes[0,0].set_title("BPSK Modulated Signal s(t)\n[Eq. 3.9: phase flips at bit boundaries]", fontsize=9)
    axes[0,0].set_xlabel("Time (µs)"); axes[0,0].set_ylabel("Amplitude")
    axes[0,0].axhline(0, color='k', lw=0.5); axes[0,0].grid(True, alpha=0.3)

    # ── Fig 2: Received signal (with noise)
    axes[0,1].plot(t_us, received[:N_show], color='gray', lw=0.8, alpha=0.85)
    axes[0,1].set_title("Received Signal r(t) — SNR 20 dB", fontsize=9)
    axes[0,1].set_xlabel("Time (µs)"); axes[0,1].set_ylabel("Amplitude")
    axes[0,1].axhline(0, color='k', lw=0.5); axes[0,1].grid(True, alpha=0.3)

    # ── Fig 3: Bipolar data d'(t) vs received decision
    n_bits_show = min(20, len(bits_tx))
    bit_positions = np.arange(n_bits_show)
    axes[0,2].step(bit_positions, [1 if b else -1 for b in bits_tx[:n_bits_show]],
                   where='post', color='tomato', lw=2, label='TX bits d\'(t)')
    axes[0,2].step(bit_positions, [1.3 if b else -1.3 for b in bits_rx[:n_bits_show]],
                   where='post', color='steelblue', lw=1.5, linestyle='--', label='RX decoded')
    axes[0,2].set_title("TX vs RX Bit Comparison (first 20 bits)", fontsize=9)
    axes[0,2].set_xlabel("Bit index"); axes[0,2].set_ylabel("Bipolar value")
    axes[0,2].legend(fontsize=8); axes[0,2].grid(True, alpha=0.3)
    axes[0,2].set_ylim(-1.8, 1.8)

    # ── Fig 4: BPSK frequency spectrum
    N   = len(s)
    fft = np.fft.fftshift(np.fft.fft(s, N))
    mag = 20 * np.log10(np.abs(fft) / N + 1e-12)
    freq = np.fft.fftshift(np.fft.fftfreq(N, d=1/FS))
    mask = np.abs(freq - FC) <= 300_000
    axes[1,0].plot((freq[mask] - FC) / 1e3, mag[mask], color='tomato', lw=1.0)
    axes[1,0].set_title("BPSK Frequency Spectrum\n[sinc² shape — Eq. 3.10]", fontsize=9)
    axes[1,0].set_xlabel("Freq offset from carrier (kHz)"); axes[1,0].set_ylabel("Magnitude (dB)")
    axes[1,0].grid(True, alpha=0.3)

    # ── Fig 5: Frame structure visualization
    ax5 = axes[1,1]
    ax5.axis('off')
    sections = [('PREAMBLE\n16 bits', 16, '#5a9fd4'),
                ('LATITUDE\n32 bits (IEEE 754)', 32, '#e07b54'),
                ('LONGITUDE\n32 bits (IEEE 754)', 32, '#6abf69')]
    x_start = 0.02
    for label, nbits, color in sections:
        width = nbits / 80 * 0.96
        rect  = plt.Rectangle((x_start, 0.3), width, 0.4,
                               facecolor=color, edgecolor='white', lw=1.5)
        ax5.add_patch(rect)
        ax5.text(x_start + width/2, 0.5, label,
                 ha='center', va='center', fontsize=8, fontweight='bold', color='white')
        x_start += width
    ax5.set_xlim(0, 1); ax5.set_ylim(0, 1)
    ax5.set_title("Frame Structure: 80-bit GPS Frame (Thesis §3.4.2)", fontsize=9)
    ax5.text(0.5, 0.1, f'Total: 80 bits  |  Symbol Rate: {SYMBOL_RATE/1e3:.0f} kHz  |  SPS: {SPS}',
             ha='center', va='center', fontsize=8, color='gray')

    # ── Fig 6: Results summary
    ax6 = axes[1,2]
    ax6.axis('off')
    summary = (
        f"BPSK GPS Results (Thesis §4.3)\n"
        f"{'─'*34}\n"
        f"TX lat  : {lat_tx:.4f}°\n"
        f"TX lon  : {lon_tx:.4f}°\n"
        f"RX lat  : {lat_rx:.4f}°\n"
        f"RX lon  : {lon_rx:.4f}°\n"
        f"{'─'*34}\n"
        f"BER     : {ber:.4f}  ({int(ber*80)}/80 errors)\n"
        f"{'─'*34}\n"
        f"Carrier : {FC/1e3:.0f} kHz SW → 3.4 GHz HW\n"
        f"SR      : {FS/1e6:.0f} MSPS\n"
        f"Sym Rate: {SYMBOL_RATE/1e3:.0f} kHz\n"
        f"Eq.     : Thesis Eq. 3.9"
    )
    ax6.text(0.05, 0.95, summary, transform=ax6.transAxes,
             fontsize=9, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='#fff3e0', alpha=0.8))

    plt.tight_layout()
    return fig


def run_bpsk_simulation(verbose=True):
    np.random.seed(42)
    LAT, LON = 19.0760, 72.8777   # Mumbai coordinates

    if verbose:
        print("=" * 60)
        print("  BPSK Simulation — GPS Coordinates")
        print("=" * 60)
        print(f"  TX Coordinates : lat={LAT}, lon={LON}")
        print(f"  Sample Rate    : {FS/1e6:.0f} MSPS")
        print(f"  Symbol Rate    : {SYMBOL_RATE/1e3:.0f} kHz")
        print(f"  Samples/Symbol : {SPS}")
        print(f"  Total bits     : 80  (16 preamble + 32 lat + 32 lon)")
        print("-" * 60)

    t, s, d, bits_tx = transmitter(LAT, LON)
    received, bits_rx, lat_rx, lon_rx = receiver(s, snr_db=20)
    ber = compute_ber(bits_tx, bits_rx)

    if verbose:
        print(f"  [RX] Decoded lat : {lat_rx:.4f}  (TX: {LAT})")
        print(f"  [RX] Decoded lon : {lon_rx:.4f}  (TX: {LON})")
        print(f"  [RX] BER         : {ber:.4f}  ({int(ber*80)}/80 bit errors)")
        print("=" * 60)

    fig = plot_bpsk_results(t, s, received, bits_tx, bits_rx, LAT, LON, lat_rx, lon_rx, ber)

    # Collect data for HTML UI
    results = {
        "tx_lat": LAT, "tx_lon": LON,
        "rx_lat": lat_rx, "rx_lon": lon_rx,
        "ber": ber,
        "bits_tx": bits_tx,
        "bits_rx": bits_rx,
        "t": t.tolist(),
        "signal": s.tolist(),
        "received": received.tolist(),
        "d_shaped": d.tolist(),
    }
    return fig, results
