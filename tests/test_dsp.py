from __future__ import annotations

import math

import numpy as np
import pytest

from spectral_workbench.dsp import (
    analyze_monophonic,
    analyze_polyphonic,
    analyze_spectral,
    apply_harmonic_interpretation,
    compute_spectrogram,
    detect_average_peaks,
    detect_frame_peaks,
    estimate_polyphonic_notes,
)
from spectral_workbench.models import (
    AnalysisSettings,
    AudioData,
    SpectralPeak,
    TuningSettings,
)
from spectral_workbench.pitch import cents_between


def tone(
    frequency: float, duration: float = 1.0, sample_rate: int = 44_100, amplitude: float = 0.5
) -> AudioData:
    time = np.arange(round(duration * sample_rate), dtype=float) / sample_rate
    fade = min(round(0.01 * sample_rate), len(time) // 4)
    envelope = np.ones_like(time)
    if fade:
        envelope[:fade] = np.linspace(0, 1, fade)
        envelope[-fade:] = np.linspace(1, 0, fade)
    samples = amplitude * envelope * np.sin(2 * np.pi * frequency * time)
    return AudioData(samples.astype(np.float32), sample_rate)


def settings(**updates) -> AnalysisSettings:
    values = dict(
        window_size=4096,
        hop_size=512,
        min_frequency=30,
        max_frequency=5_000,
        amplitude_threshold_db=-80,
        noise_margin_db=10,
        peak_prominence_db=5,
        smoothing=0,
    )
    values.update(updates)
    return AnalysisSettings(**values)


@pytest.mark.parametrize("sample_rate", [44_100, 48_000, 96_000])
@pytest.mark.parametrize("window_size", [2048, 4096, 8192])
def test_isolated_sine_frequency_accuracy(sample_rate: int, window_size: int) -> None:
    audio = tone(440.0, sample_rate=sample_rate)
    analysis_settings = settings(
        window_size=window_size,
        hop_size=window_size // 8,
        max_frequency=min(5_000, sample_rate / 2),
    )
    spectrogram = compute_spectrogram(audio.mono, sample_rate, analysis_settings)
    peaks = detect_frame_peaks(
        spectrogram, spectrogram.magnitude_db.shape[1] // 2, analysis_settings
    )
    strongest = max(peaks, key=lambda item: item.amplitude_db)
    tolerance_hz = max(0.12, 0.04 * sample_rate / window_size)
    assert strongest.frequency_hz == pytest.approx(440.0, abs=tolerance_hz)
    assert strongest.amplitude_db == pytest.approx(-6.0206, abs=0.8)


def test_isolated_sine_forms_one_stable_dominant_track() -> None:
    result = analyze_spectral(tone(440.0, duration=1.2), settings())
    dominant = [track for track in result.tracks if track.average_amplitude_db > -30]
    assert len(dominant) == 1
    assert dominant[0].average_frequency_hz == pytest.approx(440.0, abs=0.2)
    assert dominant[0].duration_s >= 1.0
    assert dominant[0].confidence > 0.85
    assert dominant[0].pitch is not None
    assert dominant[0].pitch.display.startswith("A4")
    assert result.fundamental_candidates[0].frequency_hz == pytest.approx(440.0, abs=0.3)


def test_two_resolvable_sines_and_average_spectrum() -> None:
    sample_rate = 48_000
    time = np.arange(sample_rate, dtype=float) / sample_rate
    samples = 0.45 * np.sin(2 * np.pi * 440 * time) + 0.25 * np.sin(2 * np.pi * 660 * time)
    audio = AudioData(samples.astype(np.float32), sample_rate)
    analysis_settings = settings(window_size=8192, hop_size=1024)
    spectrogram = compute_spectrogram(audio.mono, sample_rate, analysis_settings)
    peaks = detect_average_peaks(spectrogram, 0.2, 0.8, analysis_settings)
    found = [peak.frequency_hz for peak in peaks if peak.amplitude_db > -30]
    assert min(abs(value - 440) for value in found) < 0.25
    assert min(abs(value - 660) for value in found) < 0.25


def test_harmonic_interpretation_preserves_inharmonic_peak() -> None:
    sample_rate = 48_000
    duration = 1.2
    time = np.arange(round(duration * sample_rate)) / sample_rate
    frequencies = [110, 220, 330, 440, 613]
    samples = sum((0.45 / (index + 1)) * np.sin(2 * np.pi * value * time) for index, value in enumerate(frequencies))
    result = analyze_spectral(
        AudioData(samples.astype(np.float32), sample_rate),
        settings(window_size=8192, hop_size=1024, f0_min_frequency=70),
    )
    apply_harmonic_interpretation(result, 110.0)
    strong_tracks = [track for track in result.tracks if track.average_amplitude_db > -40]
    harmonic_numbers = {track.harmonic_number for track in strong_tracks}
    assert {1, 2, 3, 4}.issubset(harmonic_numbers)
    inharmonic = min(strong_tracks, key=lambda track: abs(track.average_frequency_hz - 613))
    assert inharmonic.average_frequency_hz == pytest.approx(613, abs=0.4)
    assert inharmonic.harmonic_number is None
    assert inharmonic.expected_harmonic_hz == pytest.approx(660.0)
    assert inharmonic.harmonic_deviation_cents is not None
    fundamental = min(strong_tracks, key=lambda track: abs(track.average_frequency_hz - 110))
    assert fundamental.relative_amplitude_db == pytest.approx(0.0, abs=1e-9)
    assert all(track.relative_amplitude_db is not None for track in strong_tracks)


def test_monophonic_glissando_preserves_continuous_contour() -> None:
    sample_rate = 44_100
    duration = 2.0
    time = np.arange(round(duration * sample_rate)) / sample_rate
    frequency = 220.0 * 2.0 ** (2.0 * time / duration)
    phase = 2 * np.pi * np.cumsum(frequency) / sample_rate
    samples = 0.45 * np.sin(phase)
    result = analyze_monophonic(
        AudioData(samples.astype(np.float32), sample_rate),
        settings(window_size=4096, hop_size=441, monophonic_min_frequency=100),
        TuningSettings(),
    )
    voiced = [point for point in result.monophonic_contour if point.voiced and point.frequency_hz]
    assert len(voiced) / len(result.monophonic_contour) > 0.90
    errors = []
    for point in voiced:
        expected = 220.0 * 2.0 ** (2.0 * point.time_s / duration)
        errors.append(abs(cents_between(point.frequency_hz, expected)))
    assert float(np.median(errors)) < 12
    assert result.note_events


def test_vibrato_is_not_rigidly_split_into_many_notes() -> None:
    sample_rate = 44_100
    duration = 1.5
    time = np.arange(round(duration * sample_rate)) / sample_rate
    cents = 45.0 * np.sin(2 * np.pi * 5.0 * time)
    frequency = 440.0 * 2.0 ** (cents / 1_200.0)
    phase = 2 * np.pi * np.cumsum(frequency) / sample_rate
    samples = 0.5 * np.sin(phase)
    result = analyze_monophonic(
        AudioData(samples.astype(np.float32), sample_rate),
        settings(window_size=4096, hop_size=441),
    )
    assert len(result.note_events) == 1


def test_monophonic_quantization_preserves_measured_frequency() -> None:
    result = analyze_monophonic(
        tone(445.0, duration=1.0),
        settings(
            window_size=4096,
            hop_size=441,
            smoothing=0.5,
            monophonic_quantize=True,
        ),
        TuningSettings(),
    )
    assert len(result.note_events) == 1
    note = result.note_events[0]
    assert note.average_frequency_hz == pytest.approx(440.0, abs=0.01)
    assert note.measured_average_frequency_hz == pytest.approx(445.0, abs=0.6)
    voiced = [point for point in result.monophonic_contour if point.voiced]
    assert voiced
    assert all(point.raw_frequency_hz is not None for point in voiced)


def test_silence_produces_no_false_results() -> None:
    audio = AudioData(np.zeros(44_100, dtype=np.float32), 44_100)
    spectral = analyze_spectral(audio, settings())
    monophonic = analyze_monophonic(audio, settings())
    assert spectral.peaks == []
    assert spectral.tracks == []
    assert not any(point.voiced for point in monophonic.monophonic_contour)


def test_polyphonic_output_is_explicitly_inferred() -> None:
    sample_rate = 44_100
    time = np.arange(sample_rate) / sample_rate
    chord = sum(0.18 * np.sin(2 * np.pi * frequency * time) for frequency in (261.626, 329.628, 391.995))
    result = analyze_polyphonic(AudioData(chord.astype(np.float32), sample_rate), settings())
    assert result.peaks
    assert "Experimental" in result.analysis_notes[0]
    assert all(note.kind.value == "inferred-note" for note in result.inferred_notes)
    assert all(math.isfinite(note.frequency_hz) for note in result.inferred_notes)


def test_polyphonic_candidates_honor_f0_range_not_monophonic_range() -> None:
    peaks = [
        SpectralPeak(
            frame_index=0,
            time_s=0.0,
            frequency_hz=frequency,
            amplitude_db=-3.0 - index * 3.0,
            confidence=1.0,
        )
        for index, frequency in enumerate((200.0, 400.0, 600.0))
    ]
    candidates = estimate_polyphonic_notes(
        peaks,
        settings(
            f0_min_frequency=300.0,
            f0_max_frequency=1_000.0,
            monophonic_min_frequency=50.0,
        ),
    )
    assert all(note.frequency_hz >= 300.0 for note in candidates)


def test_filtered_tracks_do_not_leave_dangling_peak_links() -> None:
    result = analyze_spectral(
        tone(440.0, duration=0.08),
        settings(
            window_size=2048,
            hop_size=512,
            include_transients=False,
            minimum_partial_duration=0.5,
        ),
    )
    assert result.peaks
    assert result.tracks == []
    assert all(peak.track_id is None for peak in result.peaks)


def test_nyquist_clamp_revalidates_frequency_range() -> None:
    analysis_settings = settings(min_frequency=12_000.0, max_frequency=20_000.0)
    with pytest.raises(ValueError, match="Nyquist"):
        analysis_settings.validate(22_050)
