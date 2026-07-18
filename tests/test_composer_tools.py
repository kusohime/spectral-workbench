from __future__ import annotations

import csv
import json
import math
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from spectral_workbench.exporters import (
    export_csv,
    export_json,
    export_midi,
    export_musicxml,
    export_pitch_list,
    export_wav,
)
from spectral_workbench.models import (
    AnalysisResult,
    AnalysisSettings,
    NoteEvent,
    PartialPoint,
    PartialTrack,
    ReducedPitch,
    ReductionSettings,
    SpectralPeak,
    SpectrogramData,
    TuningSettings,
)
from spectral_workbench.pitch import cents_between, describe_frequency
from spectral_workbench.reduction import reduce_spectrum
from spectral_workbench.synthesis import (
    synthesize_note_events,
    synthesize_peaks,
    synthesize_tracks,
)


def _peak(
    frequency: float,
    amplitude: float,
    stability: float,
    *,
    identifier: str,
) -> SpectralPeak:
    return SpectralPeak(
        frame_index=2,
        time_s=0.125,
        frequency_hz=frequency,
        amplitude_db=amplitude,
        confidence=0.93,
        stability=stability,
        id=identifier,
        pitch=describe_frequency(frequency),
    )


def test_reduction_is_non_destructive_and_retains_provenance() -> None:
    peaks = [
        _peak(100.0, -12.0, 0.80, identifier="quiet-near"),
        _peak(100.5, -3.0, 0.70, identifier="loud-near"),
        _peak(300.0, -15.0, 0.95, identifier="upper"),
        _peak(900.0, -1.0, 0.10, identifier="unstable"),
    ]
    original_values = [(peak.frequency_hz, peak.pitch) for peak in peaks]
    settings = ReductionSettings(
        rank_by="strongest",
        min_frequency=80.0,
        max_frequency=1_000.0,
        amplitude_threshold_db=-30.0,
        minimum_stability=0.5,
        maximum_pitches=2,
        duplicate_tolerance_cents=20.0,
        transpose_cents=1_200.0,
        compress_to_range=True,
        target_min_frequency=180.0,
        target_max_frequency=400.0,
        quantize_divisions=24,
    )

    reduced = reduce_spectrum(peaks, settings)

    assert len(reduced) == 2
    near = next(item for item in reduced if item.original_frequency_hz == 100.5)
    assert near.source_ids == ["loud-near", "quiet-near"]
    assert any("near-duplicate" in operation for operation in near.operations)
    assert any("transposed" in operation for operation in near.operations)
    assert any("quantized to 24-EDO" in operation for operation in near.operations)
    assert all(180.0 <= item.transformed_frequency_hz <= 400.0 for item in reduced)
    assert all(item.pitch is not None for item in reduced)
    assert [(peak.frequency_hz, peak.pitch) for peak in peaks] == original_values


def test_static_and_track_synthesis_return_normalized_float_audio() -> None:
    static = synthesize_peaks(
        [_peak(440.0, -12.0, 1.0, identifier="a")],
        duration_s=0.1,
        sample_rate=8_000,
    )
    assert static.dtype == np.float32
    assert static.shape == (800,)
    assert np.max(np.abs(static)) == pytest.approx(0.95, abs=1e-6)

    track = PartialTrack(
        id="glide",
        points=[
            PartialPoint(0, 0.0, 100.0, 0.0, 1.0),
            PartialPoint(1, 0.5, 200.0, 0.0, 1.0),
            PartialPoint(2, 1.0, 300.0, 0.0, 1.0),
        ],
    )
    swept = synthesize_tracks(
        [track], sample_rate=8_000, normalize=False, fade_s=0.0
    )
    time = np.arange(8_000, dtype=np.float64) / 8_000
    # f(t) = 100 + 200t, so integrated cycles = 100t + 100t^2.
    expected = np.sin(2.0 * np.pi * (100.0 * time + 100.0 * time**2))
    assert swept.dtype == np.float32
    np.testing.assert_allclose(swept, expected, atol=2e-5)


def test_csv_and_json_keep_exact_measurements_settings_and_operations(tmp_path) -> None:
    peak = _peak(443.123456789, -17.25, 0.88, identifier="measured")
    spectrogram = SpectrogramData(
        times=np.asarray([0.0, 0.1]),
        frequencies=np.asarray([0.0, 100.0]),
        magnitude_db=np.asarray([[-80.0, -70.0], [-20.0, -30.0]]),
        window_size=2_048,
        hop_size=256,
    )
    result = AnalysisResult(
        settings=AnalysisSettings(window_size=2_048, hop_size=256),
        tuning=TuningSettings(reference_frequency=442.0),
        region_start=0.1,
        region_end=0.5,
        spectrogram=spectrogram,
        peaks=[peak],
        analysis_notes=["measured offline"],
    )
    reduced = ReducedPitch(
        source_ids=[peak.id],
        original_frequency_hz=peak.frequency_hz,
        transformed_frequency_hz=500.25,
        amplitude_db=peak.amplitude_db,
        stability=peak.stability,
        operations=["transposed +210 cents"],
        pitch=describe_frequency(500.25),
        id="reduced",
    )

    json_path = export_json(
        tmp_path / "analysis.json",
        result,
        reduced_pitches=[reduced],
        provenance={"source_path": "take.wav", "sha256": "abc123"},
        export_settings={"kind": "complete"},
    )
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["analysis"]["settings"]["window_size"] == 2_048
    assert payload["analysis"]["tuning"]["reference_frequency"] == 442.0
    assert payload["analysis"]["peaks"][0]["frequency_hz"] == 443.123456789
    assert payload["analysis"]["spectrogram"]["magnitude_db"][1][0] == -20.0
    assert payload["reduced_pitches"][0]["original_frequency_hz"] == 443.123456789
    assert payload["reduced_pitches"][0]["operations"] == ["transposed +210 cents"]
    assert payload["provenance"]["source_path"] == "take.wav"

    csv_path = export_csv(
        tmp_path / "analysis.csv",
        result,
        reduced_pitches=[reduced],
        provenance={"source_path": "take.wav"},
    )
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    measured = next(row for row in rows if row["record_type"] == "spectral_peak")
    transformed = next(row for row in rows if row["record_type"] == "reduced_pitch")
    assert float(measured["frequency_hz"]) == 443.123456789
    assert json.loads(measured["analysis_settings_json"])["hop_size"] == 256
    assert json.loads(measured["provenance_json"])["source_path"] == "take.wav"
    assert float(transformed["original_frequency_hz"]) == 443.123456789
    assert json.loads(transformed["operations"]) == ["transposed +210 cents"]


def test_text_musicxml_and_microtonal_midi_exports(tmp_path) -> None:
    item = ReducedPitch(
        source_ids=["peak-source"],
        original_frequency_hz=443.123456789,
        transformed_frequency_hz=445.0,
        amplitude_db=-6.0,
        stability=0.9,
        operations=["transposed +7.301 cents"],
        pitch=describe_frequency(445.0),
        id="stack-note",
    )

    text_path = export_pitch_list(tmp_path / "pitches.txt", [item])
    text = text_path.read_text(encoding="utf-8")
    assert "445 Hz" in text
    assert "original 443.123456789 Hz" in text
    assert "transposed +7.301 cents" in text

    xml_path = export_musicxml(tmp_path / "pitches.musicxml", [item])
    xml_text = xml_path.read_text(encoding="utf-8")
    ET.parse(xml_path)
    assert "445 Hz" in xml_text
    assert "original 443.123456789 Hz" in xml_text
    assert "<alter>" in xml_text

    mido = pytest.importorskip("mido")
    warnings = export_midi(tmp_path / "pitches.mid", [item])
    midi = mido.MidiFile(tmp_path / "pitches.mid")
    messages = [message for message in midi.tracks[0] if not message.is_meta]
    assert any(
        message.type == "control_change" and message.control == 6 and message.value == 2
        for message in messages
    )
    assert any(message.type == "pitchwheel" and message.pitch != 0 for message in messages)
    assert any(message.type == "note_on" and message.velocity > 0 for message in messages)
    assert warnings
    assert any("pitch-bend" in warning or "pitch bend" in warning for warning in warnings)


def test_wav_export_round_trip(tmp_path) -> None:
    sf = pytest.importorskip("soundfile")
    source = synthesize_peaks([(440.0, -3.0)], duration_s=0.05, sample_rate=8_000)
    path = export_wav(tmp_path / "resynthesis.wav", source, 8_000)
    restored, sample_rate = sf.read(path, dtype="float32")
    assert sample_rate == 8_000
    assert restored.dtype == np.float32
    np.testing.assert_allclose(restored, source, atol=1e-7)


def test_reduction_quantization_retains_source_deviation() -> None:
    peak = _peak(437.0, -8.0, 1.0, identifier="exact-source")
    reduced = reduce_spectrum(
        [peak],
        ReductionSettings(
            min_frequency=20.0,
            max_frequency=20_000.0,
            maximum_pitches=1,
            duplicate_tolerance_cents=0.0,
            quantize_divisions=31,
        ),
    )[0]
    assert reduced.original_frequency_hz == 437.0
    assert reduced.transformed_frequency_hz != 437.0
    assert abs(cents_between(437.0, reduced.transformed_frequency_hz)) > 0
    assert any("source deviation" in operation for operation in reduced.operations)
    assert math.isfinite(reduced.pitch.quantization_cents)


def test_reduction_removes_duplicates_created_by_octave_compression() -> None:
    reduced = reduce_spectrum(
        [
            _peak(220.0, -3.0, 1.0, identifier="low"),
            _peak(440.0, -6.0, 1.0, identifier="high"),
        ],
        ReductionSettings(
            min_frequency=20.0,
            max_frequency=2_000.0,
            maximum_pitches=8,
            duplicate_tolerance_cents=1.0,
            compress_to_range=True,
            target_min_frequency=200.0,
            target_max_frequency=300.0,
        ),
    )
    assert len(reduced) == 1
    assert set(reduced[0].source_ids) == {"low", "high"}
    assert any("transformed duplicate" in item for item in reduced[0].operations)


def test_single_point_track_and_note_events_resynthesize_audibly() -> None:
    track = PartialTrack(
        points=[PartialPoint(0, 0.5, 440.0, -6.0, 1.0)],
        duration_s=0.1,
    )
    track_audio = synthesize_tracks(
        [track],
        sample_rate=8_000,
        start_time=0.0,
        end_time=1.0,
        normalize=False,
    )
    assert np.max(np.abs(track_audio)) > 0.1

    note_audio = synthesize_note_events(
        [NoteEvent(0.1, 0.4, 440.0, 0.9, amplitude_db=-6.0)],
        sample_rate=8_000,
        start_time=0.0,
        end_time=0.5,
        normalize=False,
    )
    assert np.max(np.abs(note_audio)) > 0.1


def test_midi_uses_physical_440_anchor_and_reuses_channels(tmp_path) -> None:
    mido = pytest.importorskip("mido")
    tuned = ReducedPitch(
        source_ids=["measured-442"],
        original_frequency_hz=442.0,
        transformed_frequency_hz=442.0,
        amplitude_db=-3.0,
        stability=1.0,
    )
    path = tmp_path / "a4-442.mid"
    export_midi(path, [tuned], tuning=TuningSettings(reference_frequency=442.0))
    messages = [message for message in mido.MidiFile(path).tracks[0] if not message.is_meta]
    note_on = next(message for message in messages if message.type == "note_on")
    bend = next(message for message in messages if message.type == "pitchwheel")
    represented_midi = note_on.note + bend.pitch * 2.0 / 8192.0
    represented_hz = 440.0 * 2.0 ** ((represented_midi - 69.0) / 12.0)
    assert represented_hz == pytest.approx(442.0, abs=0.004)

    events = [
        NoteEvent(index * 0.1, index * 0.1 + 0.05, 440.0 + index, 1.0)
        for index in range(20)
    ]
    warnings = export_midi(tmp_path / "sequential.mid", events)
    sequential = mido.MidiFile(tmp_path / "sequential.mid")
    note_ons = [
        message
        for message in sequential.tracks[0]
        if not message.is_meta and message.type == "note_on" and message.velocity > 0
    ]
    assert len(note_ons) == 20
    assert not any("omitted" in warning for warning in warnings)

    boundary_events = [NoteEvent(0.0, 1.0, 440.0 + index, 1.0) for index in range(15)]
    boundary_events.append(NoteEvent(1.0, 2.0, 445.0, 1.0))
    boundary_path = tmp_path / "boundary-reuse.mid"
    export_midi(boundary_path, boundary_events)
    absolute_tick = 0
    timed_messages = []
    for message in mido.MidiFile(boundary_path).tracks[0]:
        absolute_tick += message.time
        if not message.is_meta:
            timed_messages.append((absolute_tick, message))
    reused_note = next(
        message
        for tick, message in timed_messages
        if tick == 480 and message.type == "note_on" and message.velocity > 0
    )
    same_tick = [
        message
        for tick, message in timed_messages
        if tick == 480 and getattr(message, "channel", None) == reused_note.channel
    ]
    assert [message.type for message in same_tick] == [
        "note_off",
        "pitchwheel",
        "pitchwheel",
        "note_on",
    ]
    assert same_tick[1].pitch == 0
    assert same_tick[2].pitch != 0


def test_empty_csv_still_contains_analysis_metadata(tmp_path) -> None:
    analysis = AnalysisResult(
        settings=AnalysisSettings(),
        tuning=TuningSettings(reference_frequency=443.0),
        region_start=0.0,
        region_end=1.0,
    )
    output = export_csv(
        tmp_path / "silence.csv",
        analysis,
        provenance={"source_name": "silence.wav"},
    )
    with output.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["record_type"] == "analysis_metadata"
    assert json.loads(rows[0]["tuning_settings_json"])["reference_frequency"] == 443.0
    assert json.loads(rows[0]["provenance_json"])["source_name"] == "silence.wav"


def test_csv_trajectory_pitch_and_deviation_match_each_point(tmp_path) -> None:
    tuning = TuningSettings(reference_frequency=442.0)
    track = PartialTrack(
        points=[
            PartialPoint(0, 0.0, 442.0, -3.0, 1.0),
            PartialPoint(1, 0.1, 445.0, -4.0, 1.0),
        ],
        average_frequency_hz=443.5,
        average_amplitude_db=-3.5,
        harmonic_number=1,
        expected_harmonic_hz=442.0,
        pitch=describe_frequency(443.5, tuning),
    )
    analysis = AnalysisResult(
        settings=AnalysisSettings(),
        tuning=tuning,
        region_start=0.0,
        region_end=0.1,
        tracks=[track],
    )
    output = export_csv(tmp_path / "trajectory.csv", analysis)
    with output.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    point = next(
        row
        for row in rows
        if row["record_type"] == "partial_track_point"
        and float(row["frequency_hz"]) == 445.0
    )
    expected_pitch = describe_frequency(445.0, tuning)
    assert float(point["cents_from_12tet"]) == pytest.approx(
        expected_pitch.cents_from_12tet
    )
    assert float(point["harmonic_deviation_hz"]) == pytest.approx(3.0)
