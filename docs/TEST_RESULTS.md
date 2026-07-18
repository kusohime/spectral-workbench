# Test results

Generated 2026-07-17 07:53 UTC on Windows-11-10.0.26200-SP0.
Python 3.12.10, NumPy 2.5.1, SciPy 1.18.0.

## Synthetic 440 Hz accuracy

Hann STFT, 2× zero padding, quadratic interpolation in log magnitude. The physical resolving power remains `sample rate / window size`.

| Sample rate | Window | Detected Hz | Error Hz | Error cents | Amplitude dBFS |
|---:|---:|---:|---:|---:|---:|
| 44,100 | 2,048 | 439.97771 | -0.02229 | -0.0877 | -6.019 |
| 44,100 | 4,096 | 439.98265 | -0.01735 | -0.0683 | -6.016 |
| 44,100 | 8,192 | 440.00261 | +0.00261 | +0.0103 | -6.008 |
| 48,000 | 2,048 | 439.98402 | -0.01598 | -0.0629 | -6.009 |
| 48,000 | 4,096 | 440.00890 | +0.00890 | +0.0350 | -6.020 |
| 48,000 | 8,192 | 440.00795 | +0.00795 | +0.0313 | -6.018 |
| 96,000 | 2,048 | 439.92722 | -0.07278 | -0.2864 | -6.017 |
| 96,000 | 4,096 | 439.98402 | -0.01598 | -0.0629 | -6.009 |
| 96,000 | 8,192 | 440.00890 | +0.00890 | +0.0350 | -6.020 |

## Generated fixture measurements

Full-selection power averages at 48 kHz with an 8,192-sample Hann window. The nearest detected component is reported for every known source frequency.

| Fixture | Expected Hz | Detected Hz | Error Hz | Error cents | Amplitude dBFS |
|---|---:|---:|---:|---:|---:|
| sine_440.wav | 440.0000 | 440.00795 | +0.00795 | +0.0313 | -6.020 |
| harmonic_series_110.wav | 110.0000 | 109.99598 | -0.00402 | -0.0632 | -10.747 |
| harmonic_series_110.wav | 220.0000 | 220.00449 | +0.00449 | +0.0353 | -16.779 |
| harmonic_series_110.wav | 330.0000 | 329.99143 | -0.00857 | -0.0450 | -20.293 |
| harmonic_series_110.wav | 440.0000 | 440.00796 | +0.00796 | +0.0313 | -22.798 |
| harmonic_series_110.wav | 550.0000 | 549.99057 | -0.00943 | -0.0297 | -24.734 |
| harmonic_series_110.wav | 660.0000 | 660.00953 | +0.00953 | +0.0250 | -26.317 |
| harmonic_series_110.wav | 770.0000 | 769.99246 | -0.00754 | -0.0169 | -27.659 |
| harmonic_series_110.wav | 880.0000 | 880.00819 | +0.00819 | +0.0161 | -28.812 |
| harmonic_series_110.wav | 990.0000 | 989.99615 | -0.00385 | -0.0067 | -29.843 |
| harmonic_series_110.wav | 1100.0000 | 1100.00299 | +0.00299 | +0.0047 | -30.746 |
| harmonic_series_110.wav | 1210.0000 | 1210.00067 | +0.00067 | +0.0010 | -31.587 |
| harmonic_series_110.wav | 1320.0000 | 1319.99511 | -0.00489 | -0.0064 | -32.331 |
| two_simultaneous_tones.wav | 440.0000 | 440.00795 | +0.00795 | +0.0313 | -10.485 |
| two_simultaneous_tones.wav | 660.0000 | 660.00952 | +0.00952 | +0.0250 | -12.844 |
| c_major_chord.wav | 261.6256 | 261.63489 | +0.00933 | +0.0617 | -19.621 |
| c_major_chord.wav | 329.6276 | 329.62643 | -0.00112 | -0.0059 | -19.614 |
| c_major_chord.wav | 391.9954 | 391.98722 | -0.00822 | -0.0363 | -19.625 |
| inharmonic_collection.wav | 137.0000 | 136.99083 | -0.00917 | -0.1159 | -15.769 |
| inharmonic_collection.wav | 233.0000 | 232.99736 | -0.00264 | -0.0196 | -18.771 |
| inharmonic_collection.wav | 359.0000 | 358.99660 | -0.00340 | -0.0164 | -20.532 |
| inharmonic_collection.wav | 487.0000 | 487.00896 | +0.00896 | +0.0318 | -21.790 |
| inharmonic_collection.wav | 701.0000 | 701.00951 | +0.00951 | +0.0235 | -22.758 |
| noisy_instrumental.wav | 196.0000 | 195.95628 | -0.04372 | -0.3862 | -14.011 |
| bell_like.wav | 440.0000 | 440.00795 | +0.00795 | +0.0313 | -21.934 |
| bell_like.wav | 592.9000 | 592.90816 | +0.00816 | +0.0238 | -25.246 |
| bell_like.wav | 818.4000 | 818.40900 | +0.00900 | +0.0190 | -27.567 |
| bell_like.wav | 1165.1000 | 1165.09040 | -0.00960 | -0.0143 | -29.600 |
| bell_like.wav | 1581.4000 | 1581.39140 | -0.00860 | -0.0094 | -31.636 |

## Chromatic scale monophonic measurements

One contour frame near the center of each generated C4–B4 note is compared with its exact oscillator frequency.

| Step | Expected Hz | Detected Hz | Error Hz | Error cents |
|---:|---:|---:|---:|---:|
| 1 | 261.62557 | 261.89029 | +0.26473 | +1.7509 |
| 2 | 277.18263 | 277.43425 | +0.25162 | +1.5709 |
| 3 | 293.66477 | 293.90202 | +0.23725 | +1.3981 |
| 4 | 311.12698 | 311.35302 | +0.22604 | +1.2573 |
| 5 | 329.62756 | 329.83801 | +0.21045 | +1.1050 |
| 6 | 349.22823 | 349.43004 | +0.20181 | +1.0001 |
| 7 | 369.99442 | 370.18688 | +0.19246 | +0.9003 |
| 8 | 391.99544 | 392.17747 | +0.18204 | +0.8038 |
| 9 | 415.30470 | 415.47500 | +0.17030 | +0.7098 |
| 10 | 440.00000 | 440.17418 | +0.17418 | +0.6852 |
| 11 | 466.16376 | 466.33230 | +0.16854 | +0.6258 |
| 12 | 493.88330 | 494.04651 | +0.16321 | +0.5720 |

## Time-varying contour error

Every voiced contour frame is compared with the generated instantaneous frequency. Edge frames include the expected finite-window bias.

| Fixture | Voiced frames | Median abs Hz | Max abs Hz | Median abs cents | Max abs cents |
|---|---:|---:|---:|---:|---:|
| glissando.wav | 454 | 0.22842 | 0.33418 | 0.8337 | 2.5663 |
| vibrato.wav | 360 | 0.62874 | 1.04318 | 2.4549 | 4.2196 |

## CC0 recorded piano sample

The source describes the performance as piano C–D–E, but it provides no calibrated frequency ground truth. The table reports the continuous monophonic track's derived event averages and confidence without treating the description as a measurement.

| Event | Start s | End s | Measured average Hz | Confidence |
|---:|---:|---:|---:|---:|
| 1 | 0.049 | 0.595 | 263.61242 | 0.954 |
| 2 | 0.595 | 1.083 | 278.88756 | 0.966 |
| 3 | 1.083 | 1.414 | 295.31281 | 0.965 |

Acceptance: absolute frequency error ≤ max(0.12 Hz, 0.04 × sample-rate/window) and amplitude error ≤ 0.8 dB for the isolated -6.02 dBFS sine.

## Automated suite

The committed test suite additionally covers tuning/EDO math, harmonic and inharmonic labelling, two-tone resolution, monophonic glissando and vibrato behavior, silence, polyphonic evidence labels, audio/project round trips, reduction provenance, exports, and an offscreen application launch.

- `uv run pytest -q`: **56 passed in 2.03 seconds**
- `uv run ruff check .`: **all checks passed**
- `python -m compileall -q src scripts tests`: **passed**

## Packaged Windows smoke test

The frozen one-folder build was produced on the same Windows host from the locked dependencies. Both a plain launch and a launch that opened the CC0 OGG fixture exited successfully through the automated smoke path. The bundle explicitly contains the PyAV/FFmpeg and SoundDevice/PortAudio components needed for compressed import and recording.

- Executable: `dist/SpectralWorkbench/SpectralWorkbench.exe`
- Plain launch exit code: **0**
- Recorded OGG launch exit code: **0**
- One-folder bundle size: **318,662,231 bytes**

## Interpretation

These figures validate isolated stationary tones, not arbitrary real-world accuracy. Close modes below the window's resolving power, attacks shorter than the window, noise, crossing trajectories, missing fundamentals, and shared chord harmonics remain ambiguous. The application reports confidence and preserves measured peaks so those cases can be reviewed rather than concealed.
