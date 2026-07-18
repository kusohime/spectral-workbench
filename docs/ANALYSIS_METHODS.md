# Analysis methods

## Source and internal representation

Imported channels and recordings are preserved as contiguous float32 samples.
The analysis engine receives a separate mono downmix at the native sample rate.
This keeps the source non-destructive, though antiphase stereo can cancel during
downmix. WAV/AIFF/FLAC normally use SoundFile/libsndfile; PyAV supplies the
compressed-format fallback.

## STFT and amplitude

Frames use a periodic Hann window, selectable power-of-two length, selectable
hop, and a real FFT with 2× zero padding. If `w[n]` is the window and `X[k]` the
FFT, a non-DC bin's sinusoidal peak amplitude is approximated by

```text
A[k] = 2 |X[k]| / sum(w)
D[k] = 20 log10(max(A[k], 10^-12)) dBFS
```

DC and Nyquist omit the factor of two. Zero padding gives a finer interpolation
grid but does not improve the physical resolution `sample_rate / window_size`.
Range averaging converts dB values to power, averages, then returns to dB.

The linear-frequency STFT is canonical. Log-frequency display is a resampled
visual grid, so changing display scale cannot change measured peaks.

## Peak detection and noise floor

Within the requested band, a percentile filter estimates a local floor. A peak
must be a local maximum above both the absolute threshold and local floor plus
the chosen margin, and must satisfy the prominence control. For neighboring
log-magnitude bins `a, b, c`, quadratic interpolation uses

```text
delta = 0.5 (a - c) / (a - 2b + c)
f_peak = (k + delta) sample_rate / FFT_size
D_peak = b - 0.25 (a - c) delta
```

The result retains exact Hz/dB/time plus a confidence derived from excess SNR
and prominence. A short measured peak is not automatically called noise.

## Partial trajectories

Active tracks predict the next frequency from their last two points. A cost
matrix combines distance in cents, amplitude continuity, and gap length; the
Hungarian algorithm provides one-to-one frame assignments. Unmatched peaks give
birth to tracks, and tracks may bridge a small configured number of gaps.

Track duration and coverage raise confidence. Frequency stability measures how
stationary the track is around its amplitude-weighted average; a clean glissando
can therefore be a high-confidence trajectory with lower stationary-frequency
stability. This distinction is intentional.

## Fundamental and harmonic interpretation

Candidate F0 values are generated from strong components divided by plausible
harmonic numbers, clustered in cents, then scored with a weighted harmonic
sieve. Low harmonics and several distinct supports are rewarded. Several
candidates are shown instead of one forced answer.

For selected F0 `f0`, every component is compared with its nearest candidate
`h = round(f/f0)`:

```text
expected = h f0
delta_hz = f - expected
delta_cents = 1200 log2(f / expected)
```

Expected frequency and both deviations remain visible for every component.
Only components inside the tolerance receive the harmonic-number label;
out-of-tolerance components remain explicitly inharmonic/unassigned.

## Monophonic contour

The monophonic mode uses a YIN-style cumulative mean normalized difference
function. It chooses a sufficiently deep local lag minimum, refines the lag
quadratically, applies a silence/confidence gate, and keeps one continuous
frequency per voiced frame. Note events are a later hysteretic segmentation:
silence or a sustained pitch displacement can create a boundary, while ordinary
vibrato does not.

YIN assumes one dominant periodic source. Strong overtones, missing
fundamentals, breath/noise, and polyphony can cause octave or voicing errors.

## Experimental polyphonic hypotheses

Strong averaged peaks generate candidate fundamentals through small harmonic
divisors. A greedy harmonic sieve selects up to the requested number, discounts
already explained peak energy, and retains supporting peak IDs. Confidence is
capped below certainty. Shared harmonics, missing fundamentals, close pitches,
unknown spectra, and inharmonic material make this an experimental convenience,
not transcription truth.

## Tuning, reduction, and notation

Continuous MIDI position for reference `A4` is

```text
m = 69 + 12 log2(f / A4)
```

For `N` equal divisions, the nearest step is rounded in `N log2(f/A4)`. The
measured frequency is retained beside its quantized result. Spectrum reduction
filters and ranks exact values, merges near duplicates, then optionally
transposes, octave-folds, and quantizes. A second de-duplication pass removes
collisions introduced by those transforms. Each derived pitch records source
IDs, original Hz, and operations.

## Additive audition

Static peaks synthesize sine oscillators at measured/transformed frequency and
approximate amplitude. Tracks interpolate frequency and log amplitude; phase is
the integral of the piecewise-linear frequency curve, so it remains continuous
between points. Short fades and one final listening normalization prevent
clicks/clipping. There is no noise/transient residual or phase-accurate source
reconstruction.
