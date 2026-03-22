"""
FM Module — Frequency Modulation Transmitter & Receiver
========================================================
Based on: Magalhaes, G. (2025). Radio Frequency Environment Emulation.
          MS Thesis, University of Massachusetts Dartmouth.

Thesis Parameters (Section 3.3.3 & Chapter 4.2):
    - Sample Rate      : 1 MSPS  (1,000,000 samples/sec)
    - Audio Rate       : 48 kHz  (audio generation stage)
    - Carrier Freq     : 200 kHz (baseband; USRP upscales to 1.4 GHz in HW)
    - Message Freq     : 1 kHz   (sinusoidal audio tone)
    - Freq Deviation   : Δf = 75 kHz  (broadcast FM standard)
    - Modulation Index : β = kf*Am/fm = 75000/1000 = 75

FM Signal Equation (Thesis Eq. 3.5):
    s_FM(t) = Ac * cos(2π*fc*t + β*sin(2π*fm*t))
    or equivalently via cumulative integral (Eq. 3.4):
    s_FM(t) = Ac * cos(2π*fc*t + 2π*kf * ∫m(τ)dτ)

Carson's Rule Bandwidth (Thesis Eq. 3.6):
    BW ≈ 2*(Δf + fm) = 2*(75k + 1k) = 152 kHz

Demodulation (Section 3.3.3 — differentiate-and-rectify approach):
    1. Compute analytic signal via Hilbert transform
    2. Extract instantaneous phase → differentiate → instantaneous frequency
    3. Subtract carrier → scale by kf → recovered message
    4. Two-stage decimation: 1 MHz → 100 kHz (CIC factor 10) → 48 kHz
"""

import numpy as np
from scipy import signal
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# ─────────────────────────────────────────────────────────────
#  PARAMETERS  (matching thesis exactly)
# ─────────────────────────────────────────────────────────────
FS           = 1_000_000   # Baseband sample rate: 1 MSPS
FS_AUDIO     = 48_000      # Audio sample rate: 48 kHz
FC           = 200_000     # Baseband carrier: 200 kHz (→ 1.4 GHz via USRP)
FM           = 1_000       # Message (audio) frequency: 1 kHz
DELTA_F      = 75_000      # Peak frequency deviation: 75 kHz (broadcast FM)
KF           = DELTA_F     # Frequency deviation constant Hz/V (Am=1)
BETA         = DELTA_F / FM  # Modulation index: β = 75
DURATION     = 0.010       # 10 ms total
FRAME_SIZE   = 40_000      # FM receiver frame size (thesis: 40,000 samples)

# Carson's Rule bandwidth (Thesis Eq. 3.6)
BW_CARSON = 2 * (DELTA_F + FM)  # = 152,000 Hz = 152 kHz


# ─────────────────────────────────────────────────────────────
#  TRANSMITTER
# ─────────────────────────────────────────────────────────────

def generate_audio_message(duration=DURATION, fs_audio=FS_AUDIO, fm=FM):
    """
    Generate 1 kHz sinusoidal audio message at 48 kHz (audio rate).
    Thesis: initially generated at 48 kHz, then upsampled to 1 MHz.
    """
    N = int(duration * fs_audio)
    t = np.linspace(0, duration, N, endpoint=False)
    m = np.cos(2 * np.pi * fm * t)
    return t, m


def upsample_audio(audio, fs_audio=FS_AUDIO, fs_target=FS):
    """
    Upsample audio from 48 kHz → 1 MHz.
    Thesis: audio upsampled before FM modulation to match baseband sample rate.
    Uses polyphase resampling (rational ratio: 1,000,000 / 48,000 = 125/6).
    """
    ratio_up   = int(fs_target)
    ratio_down = int(fs_audio)
    from math import gcd
    g = gcd(ratio_up, ratio_down)
    up   = ratio_up   // g
    down = ratio_down // g
    return signal.resample_poly(audio, up, down)


def fm_modulate(message_upsampled, fs=FS, fc=FC, kf=KF):
    """
    FM Modulation — Direct Digital Synthesis via Phase Accumulator.
    Thesis Eq. 3.4:  s(t) = Ac * cos(2π*fc*t + 2π*kf * ∫m(τ)dτ)
    Thesis Eq. 3.5:  s(t) = Ac * cos(2π*fc*t + β*sin(2π*fm*t))
                             (for sinusoidal message; both equiv.)

    Implementation: cumulative sum approximates the integral.
    Phase deviation φ(t) = 2π * kf * cumsum(m) / fs
    """
    N   = len(message_upsampled)
    t   = np.linspace(0, N / fs, N, endpoint=False)

    # Phase accumulator: integral of message → phase deviation
    phase_deviation = 2 * np.pi * kf * np.cumsum(message_upsampled) / fs

    # FM signal: carrier + phase deviation
    s_fm = np.cos(2 * np.pi * fc * t + phase_deviation)
    return t, s_fm


def transmitter():
    """
    Full FM Transmitter chain:
    Audio message (48 kHz) → Upsample (1 MHz) → FM Modulate → TX signal
    """
    t_audio, audio_msg   = generate_audio_message()
    msg_upsampled        = upsample_audio(audio_msg)

    # Trim/pad to match expected length at 1 MHz
    N_target = int(DURATION * FS)
    if len(msg_upsampled) > N_target:
        msg_upsampled = msg_upsampled[:N_target]
    elif len(msg_upsampled) < N_target:
        msg_upsampled = np.pad(msg_upsampled, (0, N_target - len(msg_upsampled)))

    t_bb, fm_signal = fm_modulate(msg_upsampled)
    return t_audio, audio_msg, t_bb, msg_upsampled, fm_signal


# ─────────────────────────────────────────────────────────────
#  RECEIVER  (Differentiate-and-Rectify FM Discriminator)
# ─────────────────────────────────────────────────────────────

def add_channel_noise(sig, snr_db=30):
    """Simulate AWGN channel noise."""
    power   = np.mean(sig ** 2)
    snr_lin = 10 ** (snr_db / 10)
    noise   = np.random.normal(0, np.sqrt(power / snr_lin), len(sig))
    return sig + noise


def fm_discriminator(received_fm, fs=FS, fc=FC, kf=KF):
    """
    FM Demodulation — Differentiate-and-Rectify Approach (Section 3.3.3).

    Steps:
    1. Compute analytic (complex) signal via Hilbert transform
    2. Remove carrier: multiply by exp(-j*2π*fc*t) → baseband complex signal
    3. Extract instantaneous phase: θ(t) = angle(baseband)
    4. Unwrap phase to remove discontinuities
    5. Differentiate phase: dθ/dt = 2π * instantaneous frequency deviation
    6. Scale by (1/kf) to recover original message amplitude
    """
    N = len(received_fm)
    t = np.linspace(0, N / fs, N, endpoint=False)

    # Step 1: Analytic signal
    analytic = signal.hilbert(received_fm)

    # Step 2: Downconvert to baseband (remove carrier)
    baseband = analytic * np.exp(-1j * 2 * np.pi * fc * t)

    # Step 3 & 4: Instantaneous phase (unwrapped)
    inst_phase = np.unwrap(np.angle(baseband))

    # Step 5: Differentiate → instantaneous frequency deviation (rad/sample)
    inst_freq_rad = np.diff(inst_phase, prepend=inst_phase[0])

    # Convert rad/sample → Hz
    inst_freq_hz = inst_freq_rad * fs / (2 * np.pi)

    # Step 6: Scale to recover message (divide by kf)
    demodulated = inst_freq_hz / kf

    return demodulated


def cic_decimate(sig, factor=10):
    """
    CIC (Cascaded Integrator-Comb) Decimator — Stage 1.
    Thesis: 1 MHz → 100 kHz (decimation factor 10, 3 sections).
    Implemented as a lowpass filter + decimation (scipy).
    """
    # Anti-aliasing LPF before decimation
    cutoff = 0.9 / factor   # Normalised cutoff
    b = signal.firwin(64, cutoff)
    filtered = signal.lfilter(b, 1.0, sig)
    # Decimate
    return filtered[::factor]


def polyphase_resample(sig, up, down):
    """
    Polyphase Resampling — Stage 2.
    Thesis: 100 kHz → 48 kHz  (ratio = 48/100 = 12/25)
    Using scipy.signal.resample_poly with FIR order=5 (thesis: parameter 5).
    """
    return signal.resample_poly(sig, up, down, window=('kaiser', 5.0))


def fm_demodulate(received_fm, fs=FS):
    """
    Full FM Receiver demodulation chain:
    1. FM Discriminator (instantaneous frequency extraction)
    2. CIC Decimator: 1 MHz → 100 kHz  (factor 10)
    3. Polyphase Resample: 100 kHz → 48 kHz  (12/25)

    Returns: demodulated at each stage for plotting.
    """
    # Stage 1: FM discriminator at 1 MHz
    demod_1mhz = fm_discriminator(received_fm)

    # Stage 2: CIC decimation 1 MHz → 100 kHz (factor 10)
    demod_100k = cic_decimate(demod_1mhz, factor=10)

    # Stage 3: Polyphase resample 100 kHz → 48 kHz (12/25)
    # 100,000 * 12/25 = 48,000 Hz (exact)
    demod_48k = polyphase_resample(demod_100k, up=12, down=25)

    # Normalize amplitude
    peak = np.max(np.abs(demod_48k))
    if peak > 0:
        demod_48k = demod_48k / peak

    return demod_1mhz, demod_100k, demod_48k


def receiver(fm_signal, snr_db=30):
    """
    Full FM Receiver chain: noise → discriminator → downsample.
    """
    received       = add_channel_noise(fm_signal, snr_db)
    d_1m, d_100k, d_48k = fm_demodulate(received)
    return received, d_1m, d_100k, d_48k


# ─────────────────────────────────────────────────────────────
#  SPECTRUM UTILITY
# ─────────────────────────────────────────────────────────────

def compute_spectrum(sig, fs):
    """Two-sided FFT spectrum, magnitude in dB."""
    N    = len(sig)
    fft  = np.fft.fftshift(np.fft.fft(sig, N))
    mag  = 20 * np.log10(np.abs(fft) / N + 1e-12)
    freq = np.fft.fftshift(np.fft.fftfreq(N, d=1/fs))
    return freq, mag


# ─────────────────────────────────────────────────────────────
#  PLOTTING  (Figures matching thesis Chapter 4.2)
# ─────────────────────────────────────────────────────────────

def plot_fm_results(t_audio, audio_msg, t_bb, fm_signal,
                    received, demod_48k, fs_bb=FS, fs_audio=FS_AUDIO):
    """
    Reproduce all thesis FM figures (Figures 4.9 – 4.14).
    Layout: 2 rows × 3 columns
    """
    fig = plt.figure(figsize=(18, 10))
    fig.suptitle(
        "FM Simulation Results\n"
        "Magalhaes (2025) — RF Environment Emulation, UMass Dartmouth",
        fontsize=14, fontweight='bold', y=1.01
    )
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.55, wspace=0.35)

    # Time windows
    mask_audio_3ms = t_audio <= 0.003          # 3 ms of audio
    mask_bb_1ms    = t_bb <= 0.001             # 1 ms of baseband FM (thesis Fig 4.10)

    # ── Fig 4.9: Audio message signal (48 kHz, 1 kHz tone, 3 ms)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(t_audio[mask_audio_3ms] * 1e3, audio_msg[mask_audio_3ms],
             color='royalblue', lw=1.5)
    ax1.set_title("Fig 4.9 — Audio Message Signal (1 kHz @ 48 kHz)", fontsize=10)
    ax1.set_xlabel("Time (ms)")
    ax1.set_ylabel("Amplitude")
    ax1.set_ylim(-1.3, 1.3)
    ax1.grid(True, alpha=0.3)
    ax1.axhline(0, color='k', lw=0.5)

    # ── Fig 4.10: FM modulated signal in time domain (1 ms window)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(t_bb[mask_bb_1ms] * 1e3, fm_signal[mask_bb_1ms],
             color='darkorange', lw=0.8, alpha=0.9)
    ax2.set_title("Fig 4.10 — FM Modulated Signal (Constant Envelope)", fontsize=10)
    ax2.set_xlabel("Time (ms)")
    ax2.set_ylabel("Amplitude")
    ax2.set_ylim(-1.3, 1.3)
    ax2.grid(True, alpha=0.3)
    # Annotate constant envelope property
    ax2.axhline( 1.0, color='red',  lw=0.8, linestyle='--', alpha=0.5, label='Constant envelope')
    ax2.axhline(-1.0, color='red',  lw=0.8, linestyle='--', alpha=0.5)
    ax2.legend(fontsize=7)

    # ── Fig 4.11: FM frequency spectrum (Carson's Rule bandwidth shown)
    ax3 = fig.add_subplot(gs[0, 2])
    freq, mag = compute_spectrum(fm_signal, fs_bb)
    # Show ±300 kHz around carrier
    mask_bw = np.abs(freq - FC) <= 300_000
    ax3.plot((freq[mask_bw] - FC) / 1e3, mag[mask_bw],
             color='darkorange', lw=1.0)
    # Carson's rule boundary markers
    ax3.axvline(-BW_CARSON/2/1e3, color='green', lw=1.0, linestyle='--',
                label=f"Carson's BW: ±{BW_CARSON/2/1e3:.0f} kHz")
    ax3.axvline( BW_CARSON/2/1e3, color='green', lw=1.0, linestyle='--')
    ax3.axvline(0, color='red', lw=0.8, linestyle=':', alpha=0.5, label='Carrier')
    ax3.set_title(f"Fig 4.11 — FM Spectrum  (BW ≈ {BW_CARSON/1e3:.0f} kHz, Carson's Rule)", fontsize=9)
    ax3.set_xlabel("Frequency offset from carrier (kHz)")
    ax3.set_ylabel("Magnitude (dB)")
    ax3.legend(fontsize=7)
    ax3.grid(True, alpha=0.3)

    # ── Fig 4.12: Received FM signal in time domain (1 ms)
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.plot(t_bb[mask_bb_1ms] * 1e3, received[mask_bb_1ms],
             color='teal', lw=0.8, alpha=0.9)
    ax4.set_title("Fig 4.12 — Received FM Signal (Constant Envelope)", fontsize=10)
    ax4.set_xlabel("Time (ms)")
    ax4.set_ylabel("Amplitude")
    ax4.set_ylim(-1.3, 1.3)
    ax4.grid(True, alpha=0.3)
    ax4.axhline( 1.0, color='red',  lw=0.8, linestyle='--', alpha=0.4)
    ax4.axhline(-1.0, color='red',  lw=0.8, linestyle='--', alpha=0.4)

    # ── Fig 4.13: Received FM spectrum
    ax5 = fig.add_subplot(gs[1, 1])
    freq_r, mag_r = compute_spectrum(received, fs_bb)
    mask_bw_r = np.abs(freq_r - FC) <= 300_000
    ax5.plot((freq_r[mask_bw_r] - FC) / 1e3, mag_r[mask_bw_r],
             color='teal', lw=1.0)
    ax5.axvline(-BW_CARSON/2/1e3, color='green', lw=1.0, linestyle='--',
                label=f"Carson's BW: ±{BW_CARSON/2/1e3:.0f} kHz")
    ax5.axvline( BW_CARSON/2/1e3, color='green', lw=1.0, linestyle='--')
    ax5.set_title("Fig 4.13 — Received FM Spectrum", fontsize=10)
    ax5.set_xlabel("Frequency offset from carrier (kHz)")
    ax5.set_ylabel("Magnitude (dB)")
    ax5.legend(fontsize=7)
    ax5.grid(True, alpha=0.3)

    # ── Fig 4.14: Demodulated audio signal (at 48 kHz)
    ax6 = fig.add_subplot(gs[1, 2])
    N_audio_3ms = int(0.003 * FS_AUDIO)
    t_demod = np.linspace(0, DURATION, len(demod_48k), endpoint=False)
    mask_d  = t_demod <= 0.003

    ax6.plot(t_demod[mask_d] * 1e3, demod_48k[mask_d],
             color='green', lw=1.5, label='Recovered â(t)')
    ax6.plot(t_audio[mask_audio_3ms] * 1e3, audio_msg[mask_audio_3ms],
             'r--', lw=1.0, alpha=0.7, label='Original m(t)')
    ax6.set_title("Fig 4.14 — Demodulated Audio Signal", fontsize=10)
    ax6.set_xlabel("Time (ms)")
    ax6.set_ylabel("Amplitude")
    ax6.set_ylim(-1.3, 1.3)
    ax6.legend(fontsize=7)
    ax6.grid(True, alpha=0.3)

    # Add parameter info box
    param_text = (
        "FM Parameters (Thesis §3.3.3)\n"
        "──────────────────────────────\n"
        f"Baseband Sample Rate: {FS/1e6:.0f} MSPS\n"
        f"Audio Sample Rate  : {FS_AUDIO/1e3:.0f} kHz\n"
        f"Carrier (SW)       : {FC/1e3:.0f} kHz\n"
        f"Carrier (HW)       : 1.4 GHz (USRP)\n"
        f"Message Freq       : {FM/1e3:.0f} kHz\n"
        f"Freq Deviation Δf  : {DELTA_F/1e3:.0f} kHz\n"
        f"Mod Index β        : {BETA:.0f}\n"
        f"Carson's BW        : {BW_CARSON/1e3:.0f} kHz\n"
        f"Demod              : FM Discriminator\n"
        f"Decimation         : 1M→100k→48k Hz"
    )
    fig.text(0.98, 0.5, param_text, ha='right', va='center',
             fontsize=8.5, fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    plt.tight_layout()
    return fig


def run_fm_simulation(verbose=True):
    """
    Execute full FM simulation pipeline.
    Returns all intermediate signals and the figure.
    """
    if verbose:
        print("=" * 60)
        print("  FM Simulation — Magalhaes (2025) Thesis")
        print("=" * 60)
        print(f"  Baseband SR : {FS/1e6:.0f} MSPS")
        print(f"  Audio SR    : {FS_AUDIO/1e3:.0f} kHz")
        print(f"  Carrier     : {FC/1e3:.0f} kHz (SW) → 1.4 GHz (USRP HW)")
        print(f"  Message     : {FM/1e3:.0f} kHz sinusoidal audio")
        print(f"  Deviation   : Δf = {DELTA_F/1e3:.0f} kHz")
        print(f"  β           : {BETA:.0f}")
        print(f"  Carson BW   : {BW_CARSON/1e3:.0f} kHz")
        print("-" * 60)

    # ── Transmitter
    t_audio, audio_msg, t_bb, msg_up, fm_signal = transmitter()

    # ── Channel + Receiver
    received, d_1m, d_100k, d_48k = receiver(fm_signal, snr_db=30)

    # ── Align lengths for correlation
    N_audio = len(audio_msg)
    N_demod = len(d_48k)
    N_min   = min(N_audio, N_demod)
    corr    = np.corrcoef(audio_msg[:N_min], d_48k[:N_min])[0, 1]

    if verbose:
        print(f"  [TX] FM signal peak: {np.max(np.abs(fm_signal)):.4f}  (constant envelope ✓)")
        print(f"  [RX] Correlation (original vs recovered audio): {corr:.4f}")
        print(f"  [RX] Decimation stages: 1 MHz → 100 kHz → {FS_AUDIO/1e3:.0f} kHz")
        print("=" * 60)

    # ── Plot
    fig = plot_fm_results(t_audio, audio_msg, t_bb, fm_signal,
                          received, d_48k)
    return fig, t_audio, audio_msg, t_bb, fm_signal, received, d_48k
