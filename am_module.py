"""
AM Module — Amplitude Modulation Transmitter & Receiver
========================================================
Based on: Magalhaes, G. (2025). Radio Frequency Environment Emulation.
          MS Thesis, University of Massachusetts Dartmouth.

Thesis Parameters (Section 3.2.3 & Chapter 4.1):
    - Sample Rate   : 1 MSPS  (1,000,000 samples/sec)
    - Carrier Freq  : 50 kHz  (baseband; USRP upscales to 2.4 GHz in hardware)
    - Message Freq  : 1 kHz   (sinusoidal tone)
    - Modulation Idx: µ = 1.0 (100% modulation depth)
    - Frame Size    : 1024 samples

AM Signal Equation (Thesis Eq. 3.3):
    s(t) = A * (1 + µ * m(t)) * cos(2π * fc * t)
    where A = 1/(1+µ) to prevent clipping

Demodulation (Section 3.2.3):
    1. Envelope detection  : env(t) = |r(t)|
    2. DC removal          : 50 Hz LPF to estimate and subtract carrier offset
    3. Amplitude scaling   : recover original message amplitude
"""

import numpy as np
from scipy import signal
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# ─────────────────────────────────────────────────────────────
#  PARAMETERS  (matching thesis exactly)
# ─────────────────────────────────────────────────────────────
FS       = 1_000_000   # Sample rate: 1 MSPS
FC       = 50_000      # Carrier frequency: 50 kHz (baseband)
FM       = 1_000       # Message frequency: 1 kHz
MU       = 1.0         # Modulation index
DURATION = 0.010       # 10 ms total signal (thesis shows 3 ms window)
FRAME    = 1024        # Frame size (thesis: 1024 samples)


def generate_time_axis(duration=DURATION, fs=FS):
    """Generate time axis at given sample rate."""
    N = int(duration * fs)
    return np.linspace(0, duration, N, endpoint=False)


# ─────────────────────────────────────────────────────────────
#  TRANSMITTER
# ─────────────────────────────────────────────────────────────

def generate_message(t, Am=1.0, fm=FM):
    """
    Generate sinusoidal message signal.
    Eq. 3.2: m(t) = Am * cos(2π * fm * t)
    """
    return Am * np.cos(2 * np.pi * fm * t)


def am_modulate(message, t, fc=FC, mu=MU):
    """
    AM Modulation — Direct Conversion Approach.
    Eq. 3.3: s(t) = A * (1 + µ * m(t)) * cos(2π * fc * t)

    Carrier amplitude A = 1/(1+µ) prevents clipping (overmodulation guard).
    At µ=1.0: minimum envelope = A*(1 - 1) = 0  → 100% depth achieved.
    """
    A = 1.0 / (1.0 + mu)          # Amplitude scaling to prevent DAC clipping
    carrier = np.cos(2 * np.pi * fc * t)
    s = A * (1 + mu * message) * carrier
    return s, carrier


def transmitter(duration=DURATION):
    """
    Full AM Transmitter chain.
    Returns: t, message, modulated_signal, carrier
    """
    t       = generate_time_axis(duration)
    message = generate_message(t)
    s, c    = am_modulate(message, t)
    return t, message, s, c


# ─────────────────────────────────────────────────────────────
#  RECEIVER  (Envelope Detection)
# ─────────────────────────────────────────────────────────────

def lowpass_filter(signal_in, cutoff_hz, fs=FS, order=4):
    """Butterworth LPF — used for DC estimation (cutoff = 50 Hz per thesis)."""
    sos = scipy_butter_sos(cutoff_hz, fs, order)
    return signal.sosfiltfilt(sos, signal_in)


def scipy_butter_sos(cutoff_hz, fs, order=4):
    """Design Butterworth SOS filter."""
    nyq = fs / 2.0
    wn  = cutoff_hz / nyq
    wn  = np.clip(wn, 1e-6, 1 - 1e-6)   # Guard against invalid frequencies
    return signal.butter(order, wn, btype='low', output='sos')


def envelope_detect(received):
    """
    Step 1 — Envelope Detection.
    For a real AM signal: envelope = |received signal|
    (Equivalent to full-wave rectification; thesis uses magnitude of complex
     IQ samples from USRP. We replicate with Hilbert-based analytic signal.)
    """
    analytic = signal.hilbert(received)
    return np.abs(analytic)


def remove_dc(envelope, cutoff_hz=50, fs=FS):
    """
    Step 2 — DC Offset Removal.
    Thesis uses a 50 Hz cutoff LPF to estimate the DC carrier component,
    then subtracts it from the envelope.
    """
    dc_estimate = lowpass_filter(envelope, cutoff_hz, fs)
    return envelope - dc_estimate


def scale_amplitude(demodulated, mu=MU):
    """
    Step 3 — Amplitude Scaling.
    Recover original message amplitude based on modulation index.
    Scale so that peak ≈ 1.0
    """
    peak = np.max(np.abs(demodulated))
    if peak > 0:
        return demodulated / peak
    return demodulated


def am_demodulate(received):
    """
    Full AM Demodulation chain (Section 3.2.3):
    received → envelope detection → DC removal → amplitude scaling → message
    """
    env         = envelope_detect(received)
    dc_removed  = remove_dc(env)
    recovered   = scale_amplitude(dc_removed)
    return env, dc_removed, recovered


def add_channel_noise(signal_in, snr_db=30):
    """Simulate channel noise at a given SNR (dB)."""
    power    = np.mean(signal_in ** 2)
    snr_lin  = 10 ** (snr_db / 10)
    noise_pw = power / snr_lin
    noise    = np.random.normal(0, np.sqrt(noise_pw), len(signal_in))
    return signal_in + noise


def receiver(transmitted, snr_db=30):
    """
    Full AM Receiver chain.
    Adds channel noise, then demodulates.
    """
    received              = add_channel_noise(transmitted, snr_db)
    env, dc_removed, msg  = am_demodulate(received)
    return received, env, dc_removed, msg


# ─────────────────────────────────────────────────────────────
#  SPECTRUM UTILITY
# ─────────────────────────────────────────────────────────────

def compute_spectrum(sig, fs=FS):
    """
    Compute single-sided FFT spectrum (magnitude in dB).
    Returns: frequencies (Hz), magnitude (dB)
    """
    N   = len(sig)
    fft = np.fft.fftshift(np.fft.fft(sig, N))
    mag = 20 * np.log10(np.abs(fft) / N + 1e-12)
    freq = np.fft.fftshift(np.fft.fftfreq(N, d=1/fs))
    return freq, mag


# ─────────────────────────────────────────────────────────────
#  PLOTTING  (8 figures matching thesis Chapter 4.1)
# ─────────────────────────────────────────────────────────────

def plot_am_results(t, message, modulated, received, envelope, demodulated, fs=FS):
    """
    Reproduce all thesis AM figures (Figures 4.1 – 4.8).
    Layout: 2 rows × 4 columns
    """
    fig = plt.figure(figsize=(20, 10))
    fig.suptitle(
        "AM Simulation Results\n"
        "Magalhaes (2025) — RF Environment Emulation, UMass Dartmouth",
        fontsize=14, fontweight='bold', y=1.01
    )
    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.55, wspace=0.35)

    # ── Time window: show 3 ms (thesis Fig 4.1 zooms to ~3 periods of 1 kHz)
    mask_3ms = t <= 0.003

    # ── Fig 4.1: Message signal m(t) — time domain (3 ms window)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(t[mask_3ms] * 1e3, message[mask_3ms], color='royalblue', lw=1.5)
    ax1.set_title("Fig 4.1 — Message Signal m(t)", fontsize=10)
    ax1.set_xlabel("Time (ms)")
    ax1.set_ylabel("Amplitude")
    ax1.set_ylim(-1.2, 1.2)
    ax1.grid(True, alpha=0.3)
    ax1.axhline(0, color='k', lw=0.5)

    # ── Fig 4.2: Modulated AM signal s(t) — time domain (3 ms window)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(t[mask_3ms] * 1e3, modulated[mask_3ms], color='darkorange', lw=1.0)
    # Overlay envelope
    env_tx, _, _ = am_demodulate(modulated)
    ax2.plot(t[mask_3ms] * 1e3,  env_tx[mask_3ms], 'r--', lw=1.0, label='Envelope')
    ax2.plot(t[mask_3ms] * 1e3, -env_tx[mask_3ms], 'r--', lw=1.0)
    ax2.set_title("Fig 4.2 — AM Modulated Signal s(t)", fontsize=10)
    ax2.set_xlabel("Time (ms)")
    ax2.set_ylabel("Amplitude")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7)
    ax2.axhline(0, color='k', lw=0.5)

    # ── Fig 4.3: Frequency spectrum of modulated signal (±2 kHz window)
    ax3 = fig.add_subplot(gs[0, 2])
    freq, mag = compute_spectrum(modulated, fs)
    mask_2k = np.abs(freq - FC) <= 2000
    ax3.plot((freq[mask_2k] - FC) / 1e3, mag[mask_2k], color='darkorange', lw=1.0)
    ax3.set_title("Fig 4.3 — AM Spectrum (Modulated)", fontsize=10)
    ax3.set_xlabel("Frequency offset from carrier (kHz)")
    ax3.set_ylabel("Magnitude (dB)")
    ax3.axvline(-1, color='gray', lw=0.8, linestyle='--', label='±1 kHz sidebands')
    ax3.axvline( 1, color='gray', lw=0.8, linestyle='--')
    ax3.axvline( 0, color='red',  lw=0.8, linestyle='--', label='Carrier (0 Hz)')
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=7)

    # ── Spacer (top-right): SNR annotation
    ax_info = fig.add_subplot(gs[0, 3])
    ax_info.axis('off')
    info_text = (
        "AM Parameters (Thesis §3.2.3)\n"
        "─────────────────────────────\n"
        f"Sample Rate   : {FS/1e6:.1f} MSPS\n"
        f"Carrier (SW)  : {FC/1e3:.0f} kHz\n"
        f"Carrier (HW)  : 2.4 GHz (USRP)\n"
        f"Message Freq  : {FM/1e3:.0f} kHz\n"
        f"Modulation Idx: µ = {MU:.1f}\n"
        f"Frame Size    : {FRAME} samples\n"
        f"Demodulation  : Envelope Detection\n"
        f"DC Filter     : 50 Hz LPF\n"
        f"Channel SNR   : 30 dB"
    )
    ax_info.text(0.05, 0.95, info_text, transform=ax_info.transAxes,
                 fontsize=9, verticalalignment='top', fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    # ── Fig 4.4: Received raw signal — time domain (40 ms window, zoomed 3 ms)
    mask_rx = t <= 0.003
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.plot(t[mask_rx] * 1e3, received[mask_rx], color='teal', lw=0.8, alpha=0.85)
    ax4.set_title("Fig 4.4 — Received AM Signal (Raw)", fontsize=10)
    ax4.set_xlabel("Time (ms)")
    ax4.set_ylabel("Amplitude")
    ax4.grid(True, alpha=0.3)
    ax4.axhline(0, color='k', lw=0.5)

    # ── Fig 4.5: Magnitude |r(t)| — envelope of received signal
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.plot(t[mask_rx] * 1e3, envelope[mask_rx], color='purple', lw=1.2)
    ax5.set_title("Fig 4.5 — Envelope |r(t)| (Detected)", fontsize=10)
    ax5.set_xlabel("Time (ms)")
    ax5.set_ylabel("Amplitude")
    ax5.grid(True, alpha=0.3)

    # ── Fig 4.6: Demodulated message signal â(t)
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.plot(t[mask_rx] * 1e3, demodulated[mask_rx], color='green', lw=1.5,
             label='Recovered â(t)')
    ax6.plot(t[mask_rx] * 1e3, message[mask_rx], 'r--', lw=1.0, alpha=0.7,
             label='Original m(t)')
    ax6.set_title("Fig 4.6 — Demodulated Signal â(t)", fontsize=10)
    ax6.set_xlabel("Time (ms)")
    ax6.set_ylabel("Amplitude")
    ax6.set_ylim(-1.3, 1.3)
    ax6.legend(fontsize=7)
    ax6.grid(True, alpha=0.3)

    # ── Fig 4.7 + 4.8: Frequency spectra of received & demodulated
    ax7 = fig.add_subplot(gs[1, 3])
    freq_r, mag_r = compute_spectrum(received, fs)
    freq_d, mag_d = compute_spectrum(demodulated, fs)
    # Received spectrum — show around carrier ±2 kHz
    mask_r2k = np.abs(freq_r - FC) <= 2000
    ax7.plot((freq_r[mask_r2k] - FC) / 1e3, mag_r[mask_r2k],
             color='teal', lw=1.0, label='Received (Fig 4.7)')
    # Demodulated spectrum — show ±2 kHz around DC
    mask_d2k = np.abs(freq_d) <= 2000
    ax7.plot(freq_d[mask_d2k] / 1e3, mag_d[mask_d2k] - np.max(mag_d[mask_d2k]) + np.max(mag_r[mask_r2k]),
             color='green', lw=1.0, linestyle='--', label='Demodulated (Fig 4.8)')
    ax7.set_title("Fig 4.7/4.8 — Received & Demodulated Spectra", fontsize=10)
    ax7.set_xlabel("Frequency offset (kHz)")
    ax7.set_ylabel("Magnitude (dB)")
    ax7.axvline(0, color='red', lw=0.8, linestyle=':', alpha=0.6)
    ax7.axvline(1, color='gray', lw=0.8, linestyle=':', alpha=0.6)
    ax7.axvline(-1, color='gray', lw=0.8, linestyle=':', alpha=0.6)
    ax7.legend(fontsize=7)
    ax7.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def run_am_simulation(verbose=True):
    """
    Execute full AM simulation pipeline.
    Returns all intermediate signals and the figure.
    """
    if verbose:
        print("=" * 60)
        print("  AM Simulation — Magalhaes (2025) Thesis")
        print("=" * 60)
        print(f"  Sample Rate : {FS/1e6:.1f} MSPS")
        print(f"  Carrier     : {FC/1e3:.0f} kHz (SW) → 2.4 GHz (USRP HW)")
        print(f"  Message     : {FM/1e3:.0f} kHz sinusoidal")
        print(f"  Mod Index   : µ = {MU}")
        print(f"  Duration    : {DURATION*1e3:.0f} ms  ({int(DURATION*FS)} samples)")
        print("-" * 60)

    # ── Transmitter
    t, message, modulated, carrier = transmitter()

    # ── Channel + Receiver
    received, envelope, dc_removed, demodulated = receiver(modulated, snr_db=30)

    # ── Metrics
    corr = np.corrcoef(message, demodulated)[0, 1]
    if verbose:
        print(f"  [TX] Carrier amplitude A = {1/(1+MU):.4f}")
        print(f"  [TX] Peak modulated signal: {np.max(np.abs(modulated)):.4f}")
        print(f"  [RX] Correlation (original vs recovered): {corr:.4f}")
        print(f"  [RX] Message RMSE: {np.sqrt(np.mean((message - demodulated)**2)):.4f}")
        print("=" * 60)

    # ── Plot
    fig = plot_am_results(t, message, modulated, received, envelope, demodulated)
    return fig, t, message, modulated, received, envelope, demodulated
