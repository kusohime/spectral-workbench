# Technical architecture

## Decision

Use Python 3.11+ with PySide6 and pyqtgraph. The numerical engine is independent
of the interface and uses NumPy/SciPy. SoundFile handles lossless PCM formats;
PyAV supplies a bundled-codec fallback for MP3/M4A and other practical imports.
SoundDevice provides local PortAudio playback and microphone capture. No audio
or analysis data leaves the machine.

This choice favors a native single-window desktop workflow, portable scientific
code, accessible packaging with PyInstaller, and licenses compatible with
redistribution. PySide6 is LGPLv3/commercial, pyqtgraph and SoundDevice are MIT,
NumPy/SciPy are BSD-style, SoundFile is BSD (with libsndfile under LGPL), PyAV is
BSD (with the packaged FFmpeg build determining codec-license details), and Mido
is MIT. Distributors must audit the exact FFmpeg build they ship.

## Module boundaries

```text
UI (PySide6 + pyqtgraph)
  main window, aligned plots, tables, pitch stack, dialogs, background jobs
          |
Application services
  session controller, playback/recording, project and export orchestration
          |
Domain model
  immutable-ish settings, measured peaks, partial tracks, pitch hypotheses
          |
DSP engine (NumPy + SciPy)
  STFT, peak interpolation, noise model, tracking, F0, YIN, reduction, synthesis
          |
Audio adapters
  SoundFile/PyAV decoding, SoundDevice streams, WAV preservation
```

The DSP and data layers have no Qt imports. This permits deterministic headless
tests and future use from a command line or notebook. Analysis jobs run away
from the GUI thread and return plain dataclasses; widgets never own the canonical
analysis data.

## Data provenance

The source is never destructively changed. Imported multichannel samples and
recordings are preserved; analysis uses a separate mono float32 buffer. Every
derived or reduced pitch keeps its measured source frequency plus a list of
operations. A `.swork` ZIP stores a human-readable versioned manifest and
compressed NumPy arrays; recordings are embedded as float WAV while imported
sources retain relative and original absolute paths. A missing external source
is reported on reopen rather than silently ignored.

## Analysis approach

- **Spectrogram:** Hann-window STFT with selectable window/hop; dBFS display.
- **Peaks:** local maxima over an adaptive median noise floor; quadratic
  interpolation in log magnitude for sub-bin frequency and amplitude.
- **Tracks:** gated frame-to-frame assignment using predicted frequency,
  cents-distance, amplitude continuity, allowed gaps, and minimum duration.
- **Stability/confidence:** duration, SNR/prominence, link continuity, and robust
  frequency variation remain separate, inspectable values.
- **Fundamental:** weighted harmonic-sieve candidates; selecting or manually
  entering an F0 only labels credible harmonics and never deletes inharmonic
  components.
- **Monophonic:** frame-wise YIN-style difference analysis with continuity and
  silence gates. The continuous contour is preserved; note segmentation is a
  derived view.
- **Polyphonic:** experimental iterative harmonic-sieve hypotheses from measured
  peaks. Results are labelled inferred and expose confidence.
- **Resynthesis:** additive sine oscillators with amplitude/frequency envelopes;
  useful for audition, not phase-accurate reconstruction.

An STFT is selected over a constant-Q transform for the primary engine because
peak amplitude, exact frequency interpolation, and sinusoidal linking are more
direct on linear-frequency bins. A log display is produced by resampling the
visual grid, not by changing the measured data. Large windows improve low-
frequency separation but smear attacks; small windows improve time resolution
but merge nearby low partials. Those limits are shown in the interface and docs.

## File and export model

- `.swork` project: ZIP with `project.json`, compressed analysis arrays, and
  optional embedded recorded WAV;
- CSV/JSON/text: exact measured values and settings;
- PNG: current annotated spectrogram view;
- MIDI: one channel per simultaneous microtonal note with pitch bend and an
  explicit warning about bend-range/playback assumptions;
- MusicXML: practical pitch-stack approximation with fractional alterations and
  exact-frequency annotations;
- WAV: local additive resynthesis.

## Reliability strategy

- validate sample rates, selections, FFT/hop sizes, and frequency ranges at
  service boundaries;
- cap display resolution independently of analysis resolution;
- cancel or supersede stale background jobs;
- use atomic project writes;
- keep recording state explicit (idle/recording/paused/stopped);
- test DSP against generated ground truth at multiple rates and window sizes;
- smoke-test the Qt application with the offscreen platform plugin.
