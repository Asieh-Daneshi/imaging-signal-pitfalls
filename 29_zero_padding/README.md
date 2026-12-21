# 29 - Zero-padding and frequency resolution

Zero-padding before an FFT increases the number of frequency bins. It samples
the same windowed spectrum more densely but does not add observations or narrow
its spectral peaks.

Here two equal-amplitude, noise-free tones at 10.0 and 10.4 Hz are sampled at
256 Hz. The 1 s recording is the central excerpt of the 8 s recording. Both
are Hann-windowed before the FFT, and the amplitudes are scaled by the sum of
the original window weights (not the padded length).

## Result (from the script)

| Recording | Observed samples | FFT length | Bin spacing (Hz) | Detected peaks (Hz) |
|---|---:|---:|---:|---|
| 1 s, no padding | 256 | 256 | 1 | 10.000 |
| Same 1 s, zero-padded | 256 | 16,384 | 0.015625 | 10.203 |
| 8 s, zero-padded | 2,048 | 16,384 | 0.015625 | 10.000, 10.406 |

Peaks are local maxima with amplitude above 0.5 in the 8-12 Hz band.

What to notice:

- The original FFT bins lie exactly on the densely sampled spectrum after
  zero-padding. The script checks this numerically.
- Zero-padding makes the combined peak easier to locate, but does not separate
  the two tones in the short recording.
- At the same FFT length, collecting more data separates the peaks because
  the longer observation window narrows the main lobes.
- A denser FFT grid can help estimate the position of an already-resolved peak.
  It is not a substitute for sufficient observation duration. Resolving power
  also depends on the window, noise, relative amplitudes and estimation method.
  For time-varying signals, longer windows trade temporal localisation for
  spectral resolution.

The data are synthetic. The example is illustrative, not a universal
resolution threshold.

## Run

```bash
python zero_padding.py
```

The script saves `zero_padding.png` next to itself and checks the reported
peak counts and frequencies.
