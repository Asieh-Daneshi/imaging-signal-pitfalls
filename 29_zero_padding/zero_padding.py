"""Pitfall 29: confusing FFT bin spacing with frequency resolution.

Two equal-amplitude sinusoids at 10.0 and 10.4 Hz are sampled at 256 Hz.
Compare the same 1 s recording with and without zero-padding, and an
8 s recording with the same padded FFT length. All spectra use a Hann
window and the amplitude normalisation depends on the observed samples,
not on the FFT length.

Run: python zero_padding.py
"""
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

FS = 256
FREQS = (10.0, 10.4)
NFFT = 16384


def make_signal(duration):
    # Centre both recordings at t = 0 so the shorter is a subset of the longer.
    t = (np.arange(int(FS * duration)) - int(FS * duration) / 2) / FS
    return sum(np.cos(2 * np.pi * f * t) for f in FREQS)


def spectrum(x, nfft):
    """One-sided amplitude spectrum; zero-pad after windowing."""
    window = np.hanning(len(x))
    f = np.fft.rfftfreq(nfft, 1 / FS)
    amp = 2 * np.abs(np.fft.rfft(x * window, n=nfft)) / window.sum()
    amp[0] /= 2
    if nfft % 2 == 0:
        amp[-1] /= 2
    return f, amp


def main():
    short = make_signal(1)
    long = make_signal(8)
    f_raw, a_raw = spectrum(short, len(short))
    f_pad, a_pad = spectrum(short, NFFT)
    f_long, a_long = spectrum(long, NFFT)

    # Every original FFT bin is present on the padded grid.
    np.testing.assert_allclose(a_raw, a_pad[::NFFT // len(short)], atol=1e-12)

    def peak_frequencies(f, a):
        idx, _ = find_peaks(a, height=0.5)
        return f[idx][(f[idx] >= 8) & (f[idx] <= 12)]

    peaks_short = peak_frequencies(f_pad, a_pad)
    peaks_long = peak_frequencies(f_long, a_long)
    assert len(peaks_short) == 1
    assert len(peaks_long) == 2
    np.testing.assert_allclose(peaks_long, FREQS, atol=FS / NFFT)

    for name, x, f, a in [
        ("1 s, original FFT", short, f_raw, a_raw),
        ("1 s, zero-padded FFT", short, f_pad, a_pad),
        ("8 s, zero-padded FFT", long, f_long, a_long),
    ]:
        print(f"{name}: {len(x)} samples, bin spacing {f[1]:.6f} Hz, "
              f"peaks (Hz) {np.round(peak_frequencies(f, a), 3)}")

    fig, axes = plt.subplots(3, 1, figsize=(7.8, 8.5), sharex=True, sharey=True)
    colors = ("#596a7b", "#21618c", "#087e72")
    cases = [
        (f_raw, a_raw, "1 s of data | 256-point FFT", "Bin spacing: 1 Hz"),
        (f_pad, a_pad, "Same 1 s | zero-padded FFT", "Bin spacing: 0.015625 Hz"),
        (f_long, a_long, "8 s of actual data | same padded FFT", "Bin spacing: 0.015625 Hz"),
    ]
    for i, (ax, (f, a, title, spacing)) in enumerate(zip(axes, cases)):
        for k, frequency in enumerate(FREQS):
            ax.axvline(frequency, color="#a75b29", linestyle="--", linewidth=1.2,
                       alpha=0.85, label="True frequencies" if k == 0 else None)
        if i == 0:
            marker, stems, baseline = ax.stem(f, a, basefmt=" ")
            plt.setp(marker, color=colors[i], markersize=6)
            plt.setp(stems, color=colors[i], linewidth=1.5)
        else:
            ax.plot(f, a, color=colors[i], linewidth=2.4)
        if i == 1:
            ax.scatter(f_raw, a_raw, s=30, color=colors[0], zorder=3,
                       label="Original FFT bins")
            ax.legend(loc="upper right", frameon=False, fontsize=9)
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=10)
        ax.text(0.98, 0.82 if i != 1 else 0.63, spacing, ha="right", va="top",
                transform=ax.transAxes, fontsize=10, color="#40515d")
        ax.set_xlim(8, 12.5)
        ax.set_ylim(0, 2.15)
        ax.set_ylabel("Amplitude")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
    axes[0].legend(loc="upper left", frameon=False, fontsize=9)
    axes[-1].set_xlabel("Frequency (Hz)")
    fig.suptitle("A finer FFT grid is not finer resolution", fontsize=19,
                 fontweight="bold", y=0.976)
    fig.text(0.5, 0.925, "Two synthetic tones: 10.0 Hz and 10.4 Hz  |  Hann window",
             ha="center", color="#40515d", fontsize=11)
    fig.tight_layout(rect=(0.03, 0.03, 0.98, 0.905), h_pad=2.0)
    output = Path(__file__).with_name("zero_padding.png")
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved figure: {output}")


if __name__ == "__main__":
    main()
