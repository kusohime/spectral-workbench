"""Run deterministic DSP accuracy checks and write a human-readable report."""

from __future__ import annotations

import platform
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy

from spectral_workbench.audio import import_audio
from spectral_workbench.dsp import (
    analyze_monophonic,
    compute_spectrogram,
    detect_average_peaks,
    detect_frame_peaks,
)
from spectral_workbench.models import AnalysisSettings
from spectral_workbench.pitch import cents_between

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"


def measure_sine(sample_rate: int, window_size: int, frequency: float = 440.0) -> dict:
    time = np.arange(sample_rate, dtype=float) / sample_rate
    samples = 0.5 * np.sin(2 * np.pi * frequency * time)
    settings = AnalysisSettings(
        window_size=window_size,
        hop_size=window_size // 8,
        min_frequency=30,
        max_frequency=min(5_000, sample_rate / 2),
        smoothing=0,
    )
    spectrogram = compute_spectrogram(samples, sample_rate, settings)
    peaks = detect_frame_peaks(spectrogram, spectrogram.magnitude_db.shape[1] // 2, settings)
    strongest = max(peaks, key=lambda peak: peak.amplitude_db)
    return {
        "sample_rate": sample_rate,
        "window": window_size,
        "detected": strongest.frequency_hz,
        "hz_error": strongest.frequency_hz - frequency,
        "cent_error": cents_between(strongest.frequency_hz, frequency),
        "amplitude": strongest.amplitude_db,
    }


def measure_fixture(filename: str, expected: list[float]) -> list[dict]:
    audio = import_audio(FIXTURES / filename)
    settings = AnalysisSettings(
        window_size=8_192,
        hop_size=1_024,
        min_frequency=30,
        max_frequency=min(8_000, audio.sample_rate / 2),
        amplitude_threshold_db=-90,
        max_partials=128,
        smoothing=0,
    )
    spectrogram = compute_spectrogram(audio.mono, audio.sample_rate, settings)
    peaks = detect_average_peaks(
        spectrogram, 0.0, audio.duration, settings
    )
    measurements: list[dict] = []
    for target in expected:
        closest = min(peaks, key=lambda peak: abs(peak.frequency_hz - target))
        measurements.append(
            {
                "fixture": filename,
                "expected": target,
                "detected": closest.frequency_hz,
                "hz_error": closest.frequency_hz - target,
                "cent_error": cents_between(closest.frequency_hz, target),
                "amplitude": closest.amplitude_db,
            }
        )
    return measurements


def measure_recorded_notes(filename: str) -> list[dict]:
    audio = import_audio(FIXTURES / filename)
    result = analyze_monophonic(
        audio,
        AnalysisSettings(
            window_size=4_096,
            hop_size=256,
            smoothing=0.2,
            monophonic_min_frequency=100,
            monophonic_max_frequency=600,
            monophonic_silence_db=-50,
        ),
    )
    return [
        {
            "index": index,
            "start": note.start_time,
            "end": note.end_time,
            "detected": note.measured_average_frequency_hz
            or note.average_frequency_hz,
            "confidence": note.confidence,
        }
        for index, note in enumerate(result.note_events, start=1)
    ]


def measure_monophonic_targets(
    filename: str, targets: list[float], times: list[float]
) -> list[dict]:
    audio = import_audio(FIXTURES / filename)
    result = analyze_monophonic(
        audio,
        AnalysisSettings(
            window_size=4_096,
            hop_size=256,
            smoothing=0,
            monophonic_min_frequency=100,
            monophonic_max_frequency=1_200,
            monophonic_silence_db=-55,
        ),
    )
    voiced = [
        point
        for point in result.monophonic_contour
        if point.voiced and point.frequency_hz
    ]
    rows: list[dict] = []
    for index, (target, time_s) in enumerate(zip(targets, times, strict=True), start=1):
        closest = min(voiced, key=lambda point: abs(point.time_s - time_s))
        rows.append(
            {
                "index": index,
                "expected": target,
                "detected": closest.frequency_hz,
                "hz_error": closest.frequency_hz - target,
                "cent_error": cents_between(closest.frequency_hz, target),
            }
        )
    return rows


def measure_contour(filename: str, expected_frequency) -> dict:
    audio = import_audio(FIXTURES / filename)
    result = analyze_monophonic(
        audio,
        AnalysisSettings(
            window_size=4_096,
            hop_size=256,
            smoothing=0,
            monophonic_min_frequency=100,
            monophonic_max_frequency=1_200,
            monophonic_silence_db=-55,
        ),
    )
    hz_errors: list[float] = []
    cent_errors: list[float] = []
    for point in result.monophonic_contour:
        if not point.voiced or not point.frequency_hz or point.time_s > audio.duration:
            continue
        expected = expected_frequency(point.time_s, audio.duration, audio.sample_rate)
        hz_errors.append(abs(point.frequency_hz - expected))
        cent_errors.append(abs(cents_between(point.frequency_hz, expected)))
    return {
        "fixture": filename,
        "frames": len(hz_errors),
        "median_hz": float(np.median(hz_errors)),
        "max_hz": float(np.max(hz_errors)),
        "median_cents": float(np.median(cent_errors)),
        "max_cents": float(np.max(cent_errors)),
    }


def main() -> int:
    rows = [
        measure_sine(sample_rate, window)
        for sample_rate in (44_100, 48_000, 96_000)
        for window in (2_048, 4_096, 8_192)
    ]
    fixture_rows = [
        row
        for filename, expected in (
            ("sine_440.wav", [440.0]),
            ("harmonic_series_110.wav", [110.0 * number for number in range(1, 13)]),
            ("two_simultaneous_tones.wav", [440.0, 660.0]),
            ("c_major_chord.wav", [261.625565, 329.627557, 391.995436]),
            ("inharmonic_collection.wav", [137.0, 233.0, 359.0, 487.0, 701.0]),
            ("noisy_instrumental.wav", [196.0]),
            ("bell_like.wav", [440.0, 592.9, 818.4, 1_165.1, 1_581.4]),
        )
        for row in measure_fixture(filename, expected)
    ]
    recorded_rows = measure_recorded_notes("recorded_piano_c_d_e.ogg")
    chromatic_targets = [440.0 * 2.0 ** ((midi - 69.0) / 12.0) for midi in range(60, 72)]
    chromatic_rows = measure_monophonic_targets(
        "chromatic_sine_scale.wav",
        chromatic_targets,
        [index * 0.245 + 0.11 for index in range(12)],
    )
    contour_rows = [
        measure_contour(
            "glissando.wav",
            lambda time_s, duration, sample_rate: 220.0
            * 2.0 ** (2.0 * time_s / (duration - 1.0 / sample_rate)),
        ),
        measure_contour(
            "vibrato.wav",
            lambda time_s, _duration, _sample_rate: 440.0
            * 2.0 ** ((50.0 * np.sin(2.0 * np.pi * 5.0 * time_s)) / 1_200.0),
        ),
    ]
    lines = [
        "# Test results",
        "",
        f"Generated {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} on {platform.platform()}.",
        f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}.",
        "",
        "## Synthetic 440 Hz accuracy",
        "",
        "Hann STFT, 2× zero padding, quadratic interpolation in log magnitude. "
        "The physical resolving power remains `sample rate / window size`.",
        "",
        "| Sample rate | Window | Detected Hz | Error Hz | Error cents | Amplitude dBFS |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {sample_rate:,} | {window:,} | {detected:.5f} | {hz_error:+.5f} | "
            "{cent_error:+.4f} | {amplitude:.3f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Generated fixture measurements",
            "",
            "Full-selection power averages at 48 kHz with an 8,192-sample Hann window. "
            "The nearest detected component is reported for every known source frequency.",
            "",
            "| Fixture | Expected Hz | Detected Hz | Error Hz | Error cents | Amplitude dBFS |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in fixture_rows:
        lines.append(
            "| {fixture} | {expected:.4f} | {detected:.5f} | {hz_error:+.5f} | "
            "{cent_error:+.4f} | {amplitude:.3f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Chromatic scale monophonic measurements",
            "",
            "One contour frame near the center of each generated C4–B4 note is compared "
            "with its exact oscillator frequency.",
            "",
            "| Step | Expected Hz | Detected Hz | Error Hz | Error cents |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for row in chromatic_rows:
        lines.append(
            "| {index} | {expected:.5f} | {detected:.5f} | {hz_error:+.5f} | "
            "{cent_error:+.4f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Time-varying contour error",
            "",
            "Every voiced contour frame is compared with the generated instantaneous "
            "frequency. Edge frames include the expected finite-window bias.",
            "",
            "| Fixture | Voiced frames | Median abs Hz | Max abs Hz | Median abs cents | Max abs cents |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in contour_rows:
        lines.append(
            "| {fixture} | {frames} | {median_hz:.5f} | {max_hz:.5f} | "
            "{median_cents:.4f} | {max_cents:.4f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## CC0 recorded piano sample",
            "",
            "The source describes the performance as piano C–D–E, but it provides no calibrated "
            "frequency ground truth. The table reports the continuous monophonic track's derived "
            "event averages and confidence without treating the description as a measurement.",
            "",
            "| Event | Start s | End s | Measured average Hz | Confidence |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for row in recorded_rows:
        lines.append(
            "| {index} | {start:.3f} | {end:.3f} | {detected:.5f} | "
            "{confidence:.3f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "Acceptance: absolute frequency error ≤ max(0.12 Hz, 0.04 × sample-rate/window) "
            "and amplitude error ≤ 0.8 dB for the isolated -6.02 dBFS sine.",
            "",
            "## Automated suite",
            "",
            "The committed test suite additionally covers tuning/EDO math, harmonic and inharmonic "
            "labelling, two-tone resolution, monophonic glissando and vibrato behavior, silence, "
            "polyphonic evidence labels, audio/project round trips, reduction provenance, exports, "
            "and an offscreen application launch. Run `uv run pytest` for the current pass count.",
            "",
            "## Interpretation",
            "",
            "These figures validate isolated stationary tones, not arbitrary real-world accuracy. "
            "Close modes below the window's resolving power, attacks shorter than the window, noise, "
            "crossing trajectories, missing fundamentals, and shared chord harmonics remain ambiguous. "
            "The application reports confidence and preserves measured peaks so those cases can be "
            "reviewed rather than concealed.",
            "",
        ]
    )
    output = ROOT / "docs" / "TEST_RESULTS.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
