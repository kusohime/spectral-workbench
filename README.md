# Spectral Workbench

Spectral Workbench is a lightweight local desktop application for composers who
want to turn recorded or imported sound into inspectable spectral partials and
usable pitch collections. It keeps three operations visibly separate:

1. **Spectral-partial analysis** measures simultaneous peaks and follows them
   through time. This is the primary workflow.
2. **Monophonic pitch tracking** preserves the continuous contour of one
   melodic source before deriving note boundaries.
3. **Experimental polyphonic estimation** proposes conventional notes from a
   spectrum and labels them as inferred, with confidence and source evidence.

Audio stays on the computer. Exact measured frequencies are never replaced by
rounded notation.

![Spectral Workbench interface](artifacts/ui_screenshot_windows.png)

## Install and run

A verified Windows x64 one-folder build is available at
`dist/SpectralWorkbench/SpectralWorkbench.exe`. Keep the complete
`dist/SpectralWorkbench` folder together when moving it to another computer.

Windows, macOS, or Linux with Python 3.11 or newer is supported by the source
distribution. Python 3.12 is the tested version.

With [uv](https://docs.astral.sh/uv/):

```powershell
cd spectral-workbench
uv sync --extra dev --extra build
uv run spectral-workbench
```

With ordinary Python:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,build]"
spectral-workbench
```

On macOS/Linux, activate with `source .venv/bin/activate` instead.

The declared runtime dependencies are NumPy, SciPy, PySide6, pyqtgraph,
SoundFile/libsndfile, SoundDevice/PortAudio, PyAV/FFmpeg, and Mido. SoundFile
handles WAV, AIFF, and FLAC; PyAV is the compressed-format fallback for MP3,
M4A, and OGG. Exact codec availability depends on the FFmpeg libraries in the PyAV wheel
for the target platform.

## First analysis

1. Choose **Import audio**, or select a microphone and choose **Record**.
2. Drag the translucent region in the waveform or spectrogram.
3. Select the analysis mode and choose **Analyze selection**.
4. Inspect the aligned spectrogram, spectrum slice, sortable table, and pitch
   stack. Cyan is measured, amber is tracked, and violet is inferred.
5. Optionally choose or enter an F0, build a reduced collection, correct tracks,
   audition sine resynthesis, and export.

Recording supports input selection, level metering, clipping indication,
pause/resume/stop, explicit original-WAV saving, and automatic offline analysis
after stop. Accurate offline tracking is intentionally preferred over live
partial display.

## Command-line analysis

The GUI and headless tool use the same DSP engine:

```powershell
uv run spectral-workbench-cli tests/fixtures/bell_like.wav `
  --mode spectral --window 8192 --hop 1024 --reduce 12 --quantize 24 `
  --json bell.json --csv bell.csv --text bell.txt --project bell.swork
```

Run `uv run spectral-workbench-cli --help` for all options.

## Test and regenerate examples

```powershell
uv run python scripts/generate_test_audio.py
uv run python scripts/generate_examples.py
uv run python scripts/run_accuracy_benchmarks.py
$env:QT_QPA_PLATFORM="offscreen"
uv run pytest
```

The fixture set covers isolated and simultaneous tones, a
chromatic scale, harmonic and inharmonic collections, a chord, a noisy
instrument-like sound, a bell, glissando, vibrato, a transient, silence, and
low-level noise. It also includes a small CC0 real piano recording used by the
codec and monophonic benchmarks. See [test results](docs/TEST_RESULTS.md).

## Documentation

- [User guide](docs/USER_GUIDE.md)
- [Analysis methods](docs/ANALYSIS_METHODS.md)
- [Research and feature boundary](docs/RESEARCH.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Staged implementation plan](docs/IMPLEMENTATION_PLAN.md)
- [Packaging](docs/PACKAGING.md)
- [Known limitations](docs/KNOWN_LIMITATIONS.md)
- [Third-party notices](THIRD_PARTY_NOTICES.md)

## Project structure

```text
src/spectral_workbench/   domain models, DSP, audio, persistence, exports, UI
tests/                    deterministic unit/integration/GUI tests and fixtures
scripts/                  fixture, example, benchmark, and packaging helpers
examples/                 reopenable .swork analysis projects
docs/                     research, methods, user, test, and packaging guides
```

The application code is MIT licensed. Third-party and codec licenses remain
their own; distributors must follow the obligations described in the notices.
