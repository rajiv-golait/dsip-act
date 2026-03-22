"""
ADS-B Module — Automatic Dependent Surveillance-Broadcast
==========================================================
Based on: Magalhaes (2025), Thesis §3.6 & §4.5

NOTE: ADS-B receiver was INCOMPLETE in the original thesis due to hardware
frequency limitations. This Python implementation follows the same approach —
TX-only, with receiver challenges documented. (Thesis §4.5.2)

Parameters (Thesis §3.6.4):
    - Sample Rate  : 20 MSPS (for 0.5 µs pulse resolution)
    - Carrier      : 1.4 GHz (USRP) / 300 kHz baseband
    - Modulation   : Pulse Position Modulation (PPM)
    - Pulse Width  : 0.5 µs
    - Bit Period   : 1.0 µs
    - Preamble     : 8 µs (4 specific pulses)
    - Frame        : DF=17 (ADS-B), 112-bit extended squitter

ADS-B Signal (Eq 3.17):
    s(t) = Σ pi * g(t - i*Ts)

PPM Encoding (Eq 3.18):
    bit=1 → pulse in FIRST  half of bit period
    bit=0 → pulse in SECOND half of bit period

Message Structure:
    [Preamble 8µs] [DF 5b] [CA 3b] [ICAO 24b] [Data 56b] [CRC 24b]
    Total: 112 bits data (after preamble)
"""

import numpy as np

# ─── Parameters ───────────────────────────────────────────────
FS         = 20_000_000   # 20 MSPS
FC         = 300_000      # Baseband carrier: 300 kHz
PULSE_W    = int(FS * 0.5e-6)    # 0.5 µs pulse = 10 samples @ 20 MSPS
BIT_PERIOD = int(FS * 1.0e-6)    # 1 µs bit period = 20 samples
PREAMBLE_T = int(FS * 8.0e-6)    # 8 µs preamble = 160 samples


def crc24(bits):
    """
    CRC-24 for ADS-B error detection (Thesis §3.6.2).
    Generator polynomial: 0x1FFF409 (standard Mode S CRC)
    """
    crc = 0
    poly = 0x1FFF409
    data = list(bits)
    for b in data:
        crc = ((crc << 1) | b) ^ (poly if crc & 0x800000 else 0)
    for _ in range(24):
        crc = (crc << 1) ^ (poly if crc & 0x800000 else 0)
    return [(crc >> (23 - i)) & 1 for i in range(24)]


def encode_adsb_frame(icao=0xABCDEF, lat=19.0760, lon=72.8777, alt=10000):
    """
    Build ADS-B Extended Squitter (112-bit) frame.
    DF=17, CA=5, Type=11 (airborne position)
    """
    # DF=17 (5 bits) + CA=5 (3 bits)
    df_ca    = [1,0,0,0,1, 1,0,1]   # DF=17, CA=5

    # ICAO 24-bit address
    icao_bits = [(icao >> (23-i)) & 1 for i in range(24)]

    # Data: Type Code=11 (11 = airborne position w/ baro alt), SS=0, NICsb=0
    # Simplified position encoding
    type_code = 11  # 5 bits
    data_bits = [(type_code >> (4-i)) & 1 for i in range(5)]
    data_bits += [0, 0, 0]   # SS, NICsb

    # Altitude: encoded in 12 bits (25ft resolution, Gillham code — simplified)
    alt_enc = max(0, min(4095, (alt + 1000) // 25))
    data_bits += [(alt_enc >> (11-i)) & 1 for i in range(12)]

    # Time bit
    data_bits += [0]

    # CPR Lat/Lon encoding (simplified even-frame encoding)
    # Lat CPR: lat normalized to [0,1] × 2^17
    lat_cpr = int(((lat % 360) / 360) * (2**17)) & ((2**17) - 1)
    lon_cpr = int(((lon % 360) / 360) * (2**17)) & ((2**17) - 1)
    data_bits += [(lat_cpr >> (16-i)) & 1 for i in range(17)]
    data_bits += [(lon_cpr >> (16-i)) & 1 for i in range(17)]

    # Full message before CRC
    msg = df_ca + icao_bits + data_bits
    crc = crc24(msg)
    full_msg = msg + crc

    return full_msg  # 112 bits


def ppm_encode(bits, fs=FS, pulse_w=PULSE_W, bit_period=BIT_PERIOD):
    """
    PPM Encoding (Eq 3.18):
    bit=1 → pulse in FIRST  half [0, Ts/2)
    bit=0 → pulse in SECOND half [Ts/2, Ts)
    """
    waveform = np.zeros(len(bits) * bit_period)
    for i, b in enumerate(bits):
        start = i * bit_period
        if b == 1:
            pulse_start = start                   # First half
        else:
            pulse_start = start + bit_period // 2  # Second half
        waveform[pulse_start: pulse_start + pulse_w] = 1.0
    return waveform


def build_preamble(fs=FS, pulse_w=PULSE_W):
    """
    ADS-B Preamble: 4 pulses at 0, 1, 3.5, 4.5 µs → 8 µs total.
    Thesis §3.6.2: specific pulse positions for synchronization.
    """
    pre = np.zeros(PREAMBLE_T)
    for t_us in [0.0, 1.0, 3.5, 4.5]:
        idx = int(t_us * 1e-6 * fs)
        pre[idx: idx + pulse_w] = 1.0
    return pre


def adsb_transmit(icao=0xABCDEF, lat=19.0760, lon=72.8777, alt=10000, fc=FC, fs=FS):
    """
    Full ADS-B TX chain:
    1. Encode frame (112 bits)
    2. Build preamble (8 µs)
    3. PPM encode data bits
    4. Concatenate preamble + data
    5. Upconvert to baseband carrier
    """
    # Step 1-3
    frame_bits = encode_adsb_frame(icao, lat, lon, alt)
    preamble   = build_preamble(fs)
    data_ppm   = ppm_encode(frame_bits, fs)

    # Step 4: Full baseband pulse signal
    baseband   = np.concatenate([preamble, data_ppm])

    # Step 5: Upconvert to carrier
    N  = len(baseband)
    t  = np.arange(N) / fs
    rf = baseband * np.cos(2 * np.pi * fc * t)

    return t, rf, baseband, frame_bits, preamble, data_ppm


def run_adsb_simulation(verbose=True):
    np.random.seed(42)
    ICAO = 0x407D9F   # Example aircraft ICAO
    LAT  = 19.0760    # Mumbai
    LON  = 72.8777
    ALT  = 35000      # 35,000 ft cruising altitude

    if verbose:
        print("=" * 60)
        print("  ADS-B Simulation — Aviation Surveillance Signal")
        print("=" * 60)
        print(f"  Aircraft ICAO : 0x{ICAO:06X}")
        print(f"  Position      : lat={LAT}, lon={LON}, alt={ALT} ft")
        print(f"  Sample Rate   : {FS/1e6:.0f} MSPS")
        print(f"  Pulse Width   : 0.5 µs  ({PULSE_W} samples)")
        print(f"  Modulation    : PPM (Pulse Position Modulation)")
        print(f"  NOTE: RX implementation incomplete — same as thesis §4.5.2")
        print("-" * 60)

    t, rf, baseband, frame_bits, preamble, data_ppm = adsb_transmit(ICAO, LAT, LON, ALT)

    if verbose:
        print(f"  [TX] Frame bits     : {len(frame_bits)} (112 bits standard)")
        print(f"  [TX] Preamble samples: {len(preamble)}")
        print(f"  [TX] Data samples   : {len(data_ppm)}")
        print(f"  [TX] Total signal   : {len(rf)} samples ({len(rf)/FS*1e3:.2f} ms)")
        print(f"  [TX] Signal duration: {len(rf)/FS*1e6:.1f} µs")
        print("=" * 60)

    results = {
        "icao": f"0x{ICAO:06X}",
        "lat": LAT, "lon": LON, "alt": ALT,
        "n_bits": len(frame_bits),
        "t": t[:2000].tolist(),
        "rf_signal": rf[:2000].tolist(),
        "baseband": baseband[:2000].tolist(),
        "preamble": preamble.tolist(),
        "frame_bits": frame_bits,
    }
    return results

def plot_adsb_results(t, rf, baseband, preamble, frame_bits, icao, lat, lon, alt):
    """Plot ADS-B TX signal, preamble, PPM encoding — matching thesis §4.5."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    fig.suptitle(
        "ADS-B Simulation Results — Aviation Surveillance Signal (TX Only)\n"
        "Magalhaes (2025) — RF Environment Emulation, UMass Dartmouth",
        fontsize=13, fontweight='bold'
    )

    # Show preamble region (first 160 samples = 8 µs)
    pre_len = len(preamble)
    t_us_pre = np.arange(pre_len) / FS * 1e6

    # ── 1: Preamble baseband
    axes[0,0].step(t_us_pre, preamble, where='post', color='goldenrod', lw=1.5)
    axes[0,0].fill_between(t_us_pre, preamble, step='post', alpha=0.3, color='goldenrod')
    axes[0,0].set_title("ADS-B Preamble (8 µs)\n[4 pulses at 0, 1, 3.5, 4.5 µs — Thesis §3.6.2]", fontsize=9)
    axes[0,0].set_xlabel("Time (µs)"); axes[0,0].set_ylabel("Amplitude")
    for t_pulse in [0.0, 1.0, 3.5, 4.5]:
        axes[0,0].axvline(t_pulse, color='red', lw=0.8, linestyle='--', alpha=0.6)
    axes[0,0].set_ylim(-0.2, 1.3); axes[0,0].grid(True, alpha=0.3)

    # ── 2: Full baseband signal (preamble + data, first 2000 samples)
    N_show = min(2000, len(baseband))
    t_us_all = np.arange(N_show) / FS * 1e6
    axes[0,1].step(t_us_all, baseband[:N_show], where='post', color='goldenrod', lw=0.8)
    axes[0,1].fill_between(t_us_all, baseband[:N_show], step='post', alpha=0.25, color='goldenrod')
    axes[0,1].axvline(pre_len/FS*1e6, color='red', lw=1.0, linestyle='--', label='Preamble end (8µs)')
    axes[0,1].set_title("Full ADS-B Baseband Signal (PPM)\n[Preamble + 112-bit Data Frame]", fontsize=9)
    axes[0,1].set_xlabel("Time (µs)"); axes[0,1].set_ylabel("Amplitude")
    axes[0,1].legend(fontsize=8); axes[0,1].grid(True, alpha=0.3)

    # ── 3: RF signal (upconverted)
    axes[0,2].plot(t_us_all, rf[:N_show], color='darkorange', lw=0.6, alpha=0.8)
    axes[0,2].set_title(f"RF Signal — Upconverted to {FC/1e3:.0f} kHz Carrier\n[Real ADS-B: 1090 MHz via USRP]", fontsize=9)
    axes[0,2].set_xlabel("Time (µs)"); axes[0,2].set_ylabel("Amplitude")
    axes[0,2].grid(True, alpha=0.3)

    # ── 4: PPM encoding illustration (first 8 data bits)
    ax4 = axes[1,0]
    ax4.axis('off')
    ax4.set_title("PPM Encoding — bit=1 vs bit=0 (Thesis Eq. 3.18)", fontsize=9)
    # Draw bit=1
    ax4.add_patch(plt.Rectangle((0.05, 0.62), 0.18, 0.2, fc='goldenrod', ec='white', lw=1))
    ax4.add_patch(plt.Rectangle((0.23, 0.62), 0.18, 0.2, fc='#222', ec='#555', lw=1))
    ax4.text(0.23, 0.87, "bit = 1", ha='center', fontsize=9, fontweight='bold', color='goldenrod')
    ax4.text(0.14, 0.57, "pulse\n[0, Ts/2)", ha='center', fontsize=8, color='gray')
    ax4.text(0.32, 0.57, "no pulse\n[Ts/2, Ts)", ha='center', fontsize=8, color='gray')
    # Draw bit=0
    ax4.add_patch(plt.Rectangle((0.55, 0.62), 0.18, 0.2, fc='#222', ec='#555', lw=1))
    ax4.add_patch(plt.Rectangle((0.73, 0.62), 0.18, 0.2, fc='goldenrod', ec='white', lw=1))
    ax4.text(0.73, 0.87, "bit = 0", ha='center', fontsize=9, fontweight='bold', color='goldenrod')
    ax4.text(0.64, 0.57, "no pulse\n[0, Ts/2)", ha='center', fontsize=8, color='gray')
    ax4.text(0.82, 0.57, "pulse\n[Ts/2, Ts)", ha='center', fontsize=8, color='gray')
    ax4.text(0.5, 0.18, f"Ts = 1.0 µs  |  Pulse width = 0.5 µs  |  Sample rate = {FS/1e6:.0f} MSPS",
             ha='center', fontsize=8, color='gray')
    ax4.set_xlim(0,1); ax4.set_ylim(0,1)

    # ── 5: Frame structure
    ax5 = axes[1,1]
    ax5.axis('off')
    ax5.set_title("ADS-B 112-bit Extended Squitter Frame (Thesis §3.6.2)", fontsize=9)
    fields = [('DF=17\n5b', 5, '#e07b54'), ('CA\n3b', 3, '#5a9fd4'),
              ('ICAO\n24b', 24, '#6abf69'), ('Data\n56b', 56, '#c77dff'), ('CRC-24\n24b', 24, '#f0c040')]
    x0 = 0.01
    for label, nbits, color in fields:
        w = nbits / 112 * 0.98
        ax5.add_patch(plt.Rectangle((x0, 0.35), w, 0.35, fc=color, ec='white', lw=1.5))
        ax5.text(x0 + w/2, 0.525, label, ha='center', va='center', fontsize=7.5,
                 fontweight='bold', color='white')
        x0 += w
    ax5.text(0.5, 0.17, f'Total: 112 bits  |  Pulse rate: 1 Mb/s  |  Duration: ~120 µs', 
             ha='center', fontsize=8, color='gray')
    ax5.set_xlim(0, 1); ax5.set_ylim(0, 1)

    # ── 6: Summary
    ax6 = axes[1,2]
    ax6.axis('off')
    summary = (
        f"ADS-B TX Results (Thesis §4.5)\n"
        f"{'─'*34}\n"
        f"Aircraft ICAO : 0x{icao:06X}\n"
        f"Latitude      : {lat:.4f}°\n"
        f"Longitude     : {lon:.4f}°\n"
        f"Altitude      : {alt} ft\n"
        f"{'─'*34}\n"
        f"Frame bits    : {len(frame_bits)} (112 standard)\n"
        f"Modulation    : PPM (Pulse Position)\n"
        f"Pulse width   : 0.5 µs\n"
        f"Bit period    : 1.0 µs\n"
        f"Sample rate   : {FS/1e6:.0f} MSPS\n"
        f"Carrier SW    : {FC/1e3:.0f} kHz\n"
        f"Carrier HW    : 1.4 GHz (USRP)\n"
        f"{'─'*34}\n"
        f"NOTE: RX incomplete (thesis §4.5.2)\n"
        f"Eq.  : Thesis Eq. 3.17 & 3.18"
    )
    ax6.text(0.05, 0.97, summary, transform=ax6.transAxes,
             fontsize=8.5, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='#fffde7', alpha=0.8))

    plt.tight_layout()
    return fig


def run_adsb_simulation(verbose=True):
    np.random.seed(42)
    ICAO = 0x407D9F
    LAT  = 19.0760
    LON  = 72.8777
    ALT  = 35000

    if verbose:
        print("=" * 60)
        print("  ADS-B Simulation — Aviation Surveillance Signal")
        print("=" * 60)
        print(f"  Aircraft ICAO : 0x{ICAO:06X}")
        print(f"  Position      : lat={LAT}, lon={LON}, alt={ALT} ft")
        print(f"  Sample Rate   : {FS/1e6:.0f} MSPS")
        print(f"  Pulse Width   : 0.5 µs  ({PULSE_W} samples)")
        print(f"  Modulation    : PPM (Pulse Position Modulation)")
        print(f"  NOTE: RX implementation incomplete — same as thesis §4.5.2")
        print("-" * 60)

    t, rf, baseband, frame_bits, preamble, data_ppm = adsb_transmit(ICAO, LAT, LON, ALT)

    if verbose:
        print(f"  [TX] Frame bits     : {len(frame_bits)} (112 bits standard)")
        print(f"  [TX] Preamble samples: {len(preamble)}")
        print(f"  [TX] Total samples  : {len(rf)}")
        print(f"  [TX] Signal duration: {len(rf)/FS*1e6:.1f} µs")
        print("=" * 60)

    fig = plot_adsb_results(t, rf, baseband, preamble, frame_bits, ICAO, LAT, LON, ALT)

    results = {
        "icao": f"0x{ICAO:06X}",
        "lat": LAT, "lon": LON, "alt": ALT,
        "n_bits": len(frame_bits),
        "t": t[:2000].tolist(),
        "rf_signal": rf[:2000].tolist(),
        "baseband": baseband[:2000].tolist(),
        "preamble": preamble.tolist(),
        "frame_bits": frame_bits,
    }
    return fig, results
