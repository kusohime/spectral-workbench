"""Loss-aware analysis, notation, MIDI, and audio exporters.

CSV and JSON carry exact measured values.  MIDI and MusicXML are explicitly
derived approximations: exact frequencies are kept in annotations where the
format permits it, and MIDI export returns warnings describing representation
or playback limits.
"""

from __future__ import annotations

import base64
import csv
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import fields, is_dataclass
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np

from .models import (
    AnalysisResult,
    AudioData,
    InferredNote,
    NoteEvent,
    PartialTrack,
    PitchLabel,
    PitchSpelling,
    ReducedPitch,
    SpectralPeak,
    TuningSettings,
)
from .pitch import cents_between, describe_frequency, frequency_to_midi, midi_to_frequency
from .synthesis import normalize_audio

PathLike = str | Path
PitchItem = SpectralPeak | PartialTrack | ReducedPitch | InferredNote | NoteEvent


CSV_FIELDS = (
    "record_type",
    "evidence_kind",
    "id",
    "parent_id",
    "source_ids",
    "frame_index",
    "time_s",
    "start_time_s",
    "end_time_s",
    "duration_s",
    "frequency_hz",
    "original_frequency_hz",
    "transformed_frequency_hz",
    "average_frequency_hz",
    "amplitude_db",
    "average_amplitude_db",
    "confidence",
    "stability",
    "partial_number",
    "supporting_harmonics",
    "expected_harmonic_hz",
    "harmonic_deviation_hz",
    "harmonic_deviation_cents",
    "relative_amplitude_db",
    "visible",
    "muted",
    "marked_for_export",
    "label_override",
    "user_edited",
    "nearest_midi",
    "quantized_midi",
    "note_name",
    "octave",
    "cents_from_12tet",
    "quantization_cents",
    "pitch_display",
    "operations",
    "region_start_s",
    "region_end_s",
    "analysis_settings_json",
    "tuning_settings_json",
    "provenance_json",
    "export_settings_json",
)


def _path_and_payload(first: Any, second: Any) -> tuple[Path, Any]:
    """Accept both ``(path, payload)`` and the common legacy reverse order."""

    if isinstance(first, (str, Path)):
        return Path(first), second
    if isinstance(second, (str, Path)):
        return Path(second), first
    raise TypeError("An export path and a payload are required")


def _prepare_path(path: Path) -> Path:
    path = path.expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def to_json_data(value: Any) -> Any:
    """Convert models and NumPy values into loss-aware JSON-native values."""

    if isinstance(value, Enum):
        return value.value
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if value == math.inf:
            return "Infinity"
        if value == -math.inf:
            return "-Infinity"
        return value
    if isinstance(value, np.generic):
        return to_json_data(value.item())
    if isinstance(value, np.ndarray):
        return to_json_data(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, bytes):
        return {"encoding": "base64", "data": base64.b64encode(value).decode("ascii")}
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: to_json_data(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): to_json_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_json_data(item) for item in value]
    raise TypeError(f"Cannot serialize {type(value).__name__} to analysis JSON")


def analysis_to_dict(
    analysis: AnalysisResult | Iterable[Any],
    *,
    reduced_pitches: Iterable[ReducedPitch] | None = None,
    provenance: Mapping[str, Any] | None = None,
    export_settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the complete, versioned JSON export object."""

    payload: dict[str, Any] = {
        "format": "spectral-workbench-analysis",
        "schema_version": 1,
    }
    if isinstance(analysis, AnalysisResult):
        payload["analysis"] = to_json_data(analysis)
    else:
        payload["items"] = to_json_data(list(analysis))
    payload["reduced_pitches"] = to_json_data(list(reduced_pitches or []))
    payload["provenance"] = to_json_data(dict(provenance or {}))
    payload["export_settings"] = to_json_data(dict(export_settings or {}))
    return payload


def export_json(
    path: PathLike | AnalysisResult | Iterable[Any],
    analysis: AnalysisResult | Iterable[Any] | PathLike,
    *,
    reduced_pitches: Iterable[ReducedPitch] | None = None,
    provenance: Mapping[str, Any] | None = None,
    export_settings: Mapping[str, Any] | None = None,
    indent: int = 2,
) -> Path:
    """Write complete settings, measurements, trajectories, and provenance."""

    output_path, value = _path_and_payload(path, analysis)
    output_path = _prepare_path(output_path)
    payload = analysis_to_dict(
        value,
        reduced_pitches=reduced_pitches,
        provenance=provenance,
        export_settings=export_settings,
    )
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=indent, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return output_path


def _pitch_columns(pitch: PitchLabel | None) -> dict[str, Any]:
    if pitch is None:
        return {}
    return {
        "nearest_midi": pitch.nearest_midi,
        "quantized_midi": pitch.quantized_midi,
        "note_name": pitch.note_name,
        "octave": pitch.octave,
        "cents_from_12tet": pitch.cents_from_12tet,
        "quantization_cents": pitch.quantization_cents,
        "pitch_display": pitch.display,
    }


def _base_csv_metadata(
    analysis: AnalysisResult | None,
    provenance: Mapping[str, Any] | None,
    export_settings: Mapping[str, Any] | None,
) -> dict[str, Any]:
    def compact(value: Any) -> str:
        return json.dumps(to_json_data(value), ensure_ascii=False, separators=(",", ":"))

    return {
        "region_start_s": analysis.region_start if analysis else "",
        "region_end_s": analysis.region_end if analysis else "",
        "analysis_settings_json": compact(analysis.settings) if analysis else "",
        "tuning_settings_json": compact(analysis.tuning) if analysis else "",
        "provenance_json": compact(dict(provenance or {})),
        "export_settings_json": compact(dict(export_settings or {})),
    }


def _peak_row(peak: SpectralPeak) -> dict[str, Any]:
    return {
        "record_type": "spectral_peak",
        "evidence_kind": peak.kind.value,
        "id": peak.id,
        "source_ids": json.dumps([peak.id]),
        "frame_index": peak.frame_index,
        "time_s": peak.time_s,
        "start_time_s": peak.time_s,
        "end_time_s": peak.time_s,
        "duration_s": peak.duration_s,
        "frequency_hz": peak.frequency_hz,
        "original_frequency_hz": peak.frequency_hz,
        "transformed_frequency_hz": peak.frequency_hz,
        "amplitude_db": peak.amplitude_db,
        "confidence": peak.confidence,
        "stability": peak.stability,
        "partial_number": peak.partial_number,
        "expected_harmonic_hz": peak.expected_harmonic_hz,
        "harmonic_deviation_hz": peak.harmonic_deviation_hz,
        "harmonic_deviation_cents": peak.harmonic_deviation_cents,
        "relative_amplitude_db": peak.relative_amplitude_db,
        "visible": peak.visible,
        "muted": peak.muted,
        "marked_for_export": peak.marked_for_export,
        "label_override": peak.label_override,
        **_pitch_columns(peak.pitch),
    }


def _track_rows(
    track: PartialTrack, tuning: TuningSettings | None = None
) -> list[dict[str, Any]]:
    summary_pitch = track.pitch
    if summary_pitch is None and tuning and track.average_frequency_hz > 0:
        summary_pitch = describe_frequency(track.average_frequency_hz, tuning)
    summary = {
        "record_type": "partial_track",
        "evidence_kind": track.kind.value,
        "id": track.id,
        "source_ids": json.dumps([track.id]),
        "start_time_s": track.start_time,
        "end_time_s": track.end_time,
        "duration_s": track.duration_s,
        "frequency_hz": track.average_frequency_hz,
        "original_frequency_hz": track.average_frequency_hz,
        "transformed_frequency_hz": track.average_frequency_hz,
        "average_frequency_hz": track.average_frequency_hz,
        "amplitude_db": track.average_amplitude_db,
        "average_amplitude_db": track.average_amplitude_db,
        "confidence": track.confidence,
        "stability": track.frequency_stability,
        "partial_number": track.harmonic_number,
        "expected_harmonic_hz": track.expected_harmonic_hz,
        "harmonic_deviation_hz": track.harmonic_deviation_hz,
        "harmonic_deviation_cents": track.harmonic_deviation_cents,
        "relative_amplitude_db": track.relative_amplitude_db,
        "visible": track.visible,
        "muted": track.muted,
        "marked_for_export": track.marked_for_export,
        "label_override": track.label_override,
        "user_edited": track.user_edited,
        **_pitch_columns(summary_pitch),
    }
    rows = [summary]
    for point in track.points:
        point_pitch = describe_frequency(point.frequency_hz, tuning) if tuning else None
        expected = track.expected_harmonic_hz
        deviation_hz = point.frequency_hz - expected if expected is not None else None
        deviation_cents = (
            cents_between(point.frequency_hz, expected) if expected is not None else None
        )
        rows.append(
            {
                "record_type": "partial_track_point",
                "evidence_kind": track.kind.value,
                "id": point.peak_id or "",
                "parent_id": track.id,
                "source_ids": json.dumps([value for value in (track.id, point.peak_id) if value]),
                "frame_index": point.frame_index,
                "time_s": point.time_s,
                "start_time_s": track.start_time,
                "end_time_s": track.end_time,
                "duration_s": track.duration_s,
                "frequency_hz": point.frequency_hz,
                "original_frequency_hz": point.frequency_hz,
                "transformed_frequency_hz": point.frequency_hz,
                "average_frequency_hz": track.average_frequency_hz,
                "amplitude_db": point.amplitude_db,
                "average_amplitude_db": track.average_amplitude_db,
                "confidence": point.confidence,
                "stability": track.frequency_stability,
                "partial_number": track.harmonic_number,
                "expected_harmonic_hz": expected,
                "harmonic_deviation_hz": deviation_hz,
                "harmonic_deviation_cents": deviation_cents,
                "visible": track.visible,
                "muted": track.muted,
                "marked_for_export": track.marked_for_export,
                "label_override": track.label_override,
                "user_edited": track.user_edited,
                **_pitch_columns(point_pitch),
            }
        )
    return rows


def _reduced_row(item: ReducedPitch) -> dict[str, Any]:
    return {
        "record_type": "reduced_pitch",
        "id": item.id,
        "source_ids": json.dumps(item.source_ids, ensure_ascii=False),
        "frequency_hz": item.transformed_frequency_hz,
        "original_frequency_hz": item.original_frequency_hz,
        "transformed_frequency_hz": item.transformed_frequency_hz,
        "amplitude_db": item.amplitude_db,
        "stability": item.stability,
        "operations": json.dumps(item.operations, ensure_ascii=False),
        **_pitch_columns(item.pitch),
    }


def _analysis_csv_rows(analysis: AnalysisResult) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rows.extend(_peak_row(peak) for peak in analysis.peaks)
    for track in analysis.tracks:
        rows.extend(_track_rows(track, analysis.tuning))
    for candidate in analysis.fundamental_candidates:
        rows.append(
            {
                "record_type": "fundamental_candidate",
                "evidence_kind": candidate.kind.value,
                "frequency_hz": candidate.frequency_hz,
                "original_frequency_hz": candidate.frequency_hz,
                "transformed_frequency_hz": candidate.frequency_hz,
                "confidence": candidate.confidence,
                "supporting_harmonics": candidate.supporting_harmonics,
            }
        )
    for index, point in enumerate(analysis.monophonic_contour):
        rows.append(
            {
                "record_type": "monophonic_point",
                "id": f"monophonic_{index}",
                "time_s": point.time_s,
                "start_time_s": point.time_s,
                "end_time_s": point.time_s,
                "frequency_hz": point.frequency_hz,
                "original_frequency_hz": point.raw_frequency_hz,
                "transformed_frequency_hz": point.frequency_hz,
                "amplitude_db": point.amplitude_db,
                "confidence": point.confidence,
                **_pitch_columns(point.pitch),
            }
        )
    for note in analysis.note_events:
        rows.append(
            {
                "record_type": "note_event",
                "evidence_kind": note.kind.value,
                "id": note.id,
                "start_time_s": note.start_time,
                "end_time_s": note.end_time,
                "duration_s": note.end_time - note.start_time,
                "frequency_hz": note.average_frequency_hz,
                "original_frequency_hz": (
                    note.measured_average_frequency_hz or note.average_frequency_hz
                ),
                "transformed_frequency_hz": note.average_frequency_hz,
                "confidence": note.confidence,
                "amplitude_db": note.amplitude_db,
                "visible": note.visible,
                "muted": note.muted,
                "marked_for_export": note.marked_for_export,
                "label_override": note.label_override,
                "user_edited": note.user_edited,
                **_pitch_columns(note.pitch),
            }
        )
    for note in analysis.inferred_notes:
        rows.append(
            {
                "record_type": "inferred_note",
                "evidence_kind": note.kind.value,
                "id": note.id,
                "source_ids": json.dumps(note.source_peak_ids),
                "frequency_hz": note.frequency_hz,
                "original_frequency_hz": note.frequency_hz,
                "transformed_frequency_hz": note.frequency_hz,
                "amplitude_db": note.amplitude_db,
                "confidence": note.confidence,
                "supporting_harmonics": note.supporting_harmonics,
                "visible": note.visible,
                "muted": note.muted,
                "marked_for_export": note.marked_for_export,
                "label_override": note.label_override,
                "user_edited": note.user_edited,
                **_pitch_columns(note.pitch),
            }
        )
    return rows


def _iterable_csv_rows(items: Iterable[Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, SpectralPeak):
            rows.append(_peak_row(item))
        elif isinstance(item, PartialTrack):
            rows.extend(_track_rows(item))
        elif isinstance(item, ReducedPitch):
            rows.append(_reduced_row(item))
        elif isinstance(item, InferredNote):
            rows.append(
                {
                    "record_type": "inferred_note",
                    "evidence_kind": item.kind.value,
                    "id": item.id,
                    "source_ids": json.dumps(item.source_peak_ids),
                    "frequency_hz": item.frequency_hz,
                    "original_frequency_hz": item.frequency_hz,
                    "transformed_frequency_hz": item.frequency_hz,
                    "amplitude_db": item.amplitude_db,
                    "confidence": item.confidence,
                    "supporting_harmonics": item.supporting_harmonics,
                    "visible": item.visible,
                    "muted": item.muted,
                    "marked_for_export": item.marked_for_export,
                    "label_override": item.label_override,
                    "user_edited": item.user_edited,
                    **_pitch_columns(item.pitch),
                }
            )
        elif isinstance(item, NoteEvent):
            rows.append(
                {
                    "record_type": "note_event",
                    "evidence_kind": item.kind.value,
                    "id": item.id,
                    "start_time_s": item.start_time,
                    "end_time_s": item.end_time,
                    "duration_s": item.end_time - item.start_time,
                    "frequency_hz": item.average_frequency_hz,
                    "original_frequency_hz": (
                        item.measured_average_frequency_hz or item.average_frequency_hz
                    ),
                    "transformed_frequency_hz": item.average_frequency_hz,
                    "confidence": item.confidence,
                    "amplitude_db": item.amplitude_db,
                    "visible": item.visible,
                    "muted": item.muted,
                    "marked_for_export": item.marked_for_export,
                    "label_override": item.label_override,
                    "user_edited": item.user_edited,
                    **_pitch_columns(item.pitch),
                }
            )
        else:
            raise TypeError(f"Unsupported CSV item: {type(item).__name__}")
    return rows


def export_csv(
    path: PathLike | AnalysisResult | Iterable[Any],
    analysis: AnalysisResult | Iterable[Any] | PathLike,
    *,
    reduced_pitches: Iterable[ReducedPitch] | None = None,
    provenance: Mapping[str, Any] | None = None,
    export_settings: Mapping[str, Any] | None = None,
) -> Path:
    """Export complete numeric rows with settings/provenance on every row."""

    output_path, value = _path_and_payload(path, analysis)
    output_path = _prepare_path(output_path)
    analysis_result = value if isinstance(value, AnalysisResult) else None
    rows = (
        _analysis_csv_rows(analysis_result)
        if analysis_result is not None
        else _iterable_csv_rows(value)
    )
    rows.extend(_reduced_row(item) for item in (reduced_pitches or []))
    metadata = _base_csv_metadata(analysis_result, provenance, export_settings)

    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerow({**metadata, "record_type": "analysis_metadata"})
        for row in rows:
            writer.writerow({**metadata, **row})
    return output_path


def _items_from_payload(value: AnalysisResult | Iterable[PitchItem]) -> list[PitchItem]:
    if isinstance(value, AnalysisResult):
        if value.tracks:
            return [track for track in value.tracks if track.marked_for_export]
        if value.inferred_notes:
            return [note for note in value.inferred_notes if note.marked_for_export]
        if value.note_events:
            return [note for note in value.note_events if note.marked_for_export]
        if value.peaks:
            return [peak for peak in value.peaks if peak.marked_for_export]
        return []
    return list(value)


def _item_frequency(item: PitchItem) -> float:
    if isinstance(item, ReducedPitch):
        return float(item.transformed_frequency_hz)
    if isinstance(item, SpectralPeak):
        return float(item.frequency_hz)
    if isinstance(item, PartialTrack):
        if item.average_frequency_hz > 0:
            return float(item.average_frequency_hz)
        if item.points:
            return float(sum(point.frequency_hz for point in item.points) / len(item.points))
        return 0.0
    if isinstance(item, InferredNote):
        return float(item.frequency_hz)
    if isinstance(item, NoteEvent):
        return float(item.average_frequency_hz)
    raise TypeError(f"Unsupported pitch item: {type(item).__name__}")


def _item_amplitude(item: PitchItem) -> float:
    if isinstance(item, (ReducedPitch, SpectralPeak, InferredNote)):
        return float(item.amplitude_db)
    if isinstance(item, PartialTrack):
        return float(item.average_amplitude_db)
    return -12.0


def _item_pitch(item: PitchItem, tuning: TuningSettings) -> PitchLabel:
    pitch = getattr(item, "pitch", None)
    frequency = _item_frequency(item)
    if pitch is not None and math.isclose(
        pitch.measured_frequency_hz, frequency, rel_tol=1e-12, abs_tol=1e-12
    ):
        return pitch
    return describe_frequency(frequency, tuning)


def export_pitch_list(
    path: PathLike | AnalysisResult | Iterable[PitchItem],
    pitches: AnalysisResult | Iterable[PitchItem] | PathLike,
    *,
    tuning: TuningSettings | None = None,
) -> Path:
    """Write a plain UTF-8 pitch list while keeping exact Hz and cent values."""

    output_path, value = _path_and_payload(path, pitches)
    output_path = _prepare_path(output_path)
    tuning = tuning or (value.tuning if isinstance(value, AnalysisResult) else TuningSettings())
    lines: list[str] = []
    for item in _items_from_payload(value):
        frequency = _item_frequency(item)
        if not math.isfinite(frequency) or frequency <= 0:
            continue
        pitch = _item_pitch(item, tuning)
        display = getattr(item, "label_override", None) or pitch.display
        line = (
            f"{display}\t{frequency:.12g} Hz\t"
            f"12-TET deviation {pitch.cents_from_12tet:+.6f} cents"
        )
        if isinstance(item, ReducedPitch):
            line += f"\toriginal {item.original_frequency_hz:.12g} Hz"
            if item.operations:
                line += "\toperations: " + "; ".join(item.operations)
        lines.append(line)
    output_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return output_path


def _timed_item(item: PitchItem, default_duration_s: float) -> tuple[float, float]:
    if isinstance(item, PartialTrack) and item.points:
        start = item.start_time
        end = item.end_time
        return start, end if end > start else start + default_duration_s
    if isinstance(item, NoteEvent):
        return item.start_time, max(item.end_time, item.start_time + 0.001)
    return 0.0, default_duration_s


def export_midi(
    path: PathLike | AnalysisResult | Iterable[PitchItem],
    pitches: AnalysisResult | Iterable[PitchItem] | PathLike,
    *,
    duration_s: float = 1.0,
    tempo_bpm: float = 60.0,
    bend_range_semitones: float = 2.0,
    ticks_per_beat: int = 480,
    tuning: TuningSettings | None = None,
) -> list[str]:
    """Write a channel-per-note pitch-bend MIDI file and return warnings.

    Each used channel receives RPN 0 (pitch-bend sensitivity) before its note.
    Channel 10 is deliberately skipped because General MIDI reserves it for
    percussion, leaving fifteen simultaneous independently bent notes.
    """

    try:
        import mido
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise RuntimeError("MIDI export requires the 'mido' package") from exc

    output_path, value = _path_and_payload(path, pitches)
    output_path = _prepare_path(output_path)
    tuning = tuning or (value.tuning if isinstance(value, AnalysisResult) else TuningSettings())
    if duration_s <= 0 or not math.isfinite(duration_s):
        raise ValueError("MIDI note duration must be positive")
    if tempo_bpm <= 0 or not math.isfinite(tempo_bpm):
        raise ValueError("MIDI tempo must be positive")
    if not 0 < bend_range_semitones <= 24:
        raise ValueError("Pitch-bend range must be between zero and 24 semitones")
    if ticks_per_beat < 1:
        raise ValueError("MIDI ticks per beat must be positive")

    warnings = [
        "Microtonal playback assumes the receiving instrument honors the RPN "
        f"pitch-bend range of ±{bend_range_semitones:g} semitones."
    ]
    items = [item for item in _items_from_payload(value) if _item_frequency(item) > 0]
    channels = [channel for channel in range(16) if channel != 9]
    channel_end_times = {channel: -math.inf for channel in channels}
    scheduled: list[tuple[PitchItem, int, float, float]] = []
    omitted = 0
    for item in sorted(items, key=lambda value: _timed_item(value, duration_s)):
        start_s, end_s = _timed_item(item, duration_s)
        available = [
            channel
            for channel in channels
            if channel_end_times[channel] <= start_s + 1.0e-12
        ]
        if not available:
            omitted += 1
            continue
        channel = min(available, key=lambda value: (channel_end_times[value], value))
        channel_end_times[channel] = end_s
        scheduled.append((item, channel, start_s, end_s))
    if omitted:
        warnings.append(
            f"{omitted} pitch{'es were' if omitted != 1 else ' was'} omitted: standard MIDI "
            "has only 15 non-percussion channels for independent simultaneous bends."
        )

    midi_file = mido.MidiFile(type=0, ticks_per_beat=ticks_per_beat)
    track = mido.MidiTrack()
    midi_file.tracks.append(track)
    track.append(mido.MetaMessage("track_name", name="Spectral Workbench pitch stack", time=0))
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(tempo_bpm), time=0))

    semitones = int(math.floor(bend_range_semitones))
    cents = int(round((bend_range_semitones - semitones) * 100.0))
    used_channels = sorted({channel for _item, channel, _start, _end in scheduled})
    for channel in used_channels:
        # RPN 0,0 -> Pitch Bend Sensitivity; data entry coarse/fine; null RPN.
        track.extend(
            [
                mido.Message("control_change", channel=channel, control=101, value=0, time=0),
                mido.Message("control_change", channel=channel, control=100, value=0, time=0),
                mido.Message(
                    "control_change", channel=channel, control=6, value=semitones, time=0
                ),
                mido.Message("control_change", channel=channel, control=38, value=cents, time=0),
                mido.Message(
                    "control_change", channel=channel, control=101, value=127, time=0
                ),
                mido.Message(
                    "control_change", channel=channel, control=100, value=127, time=0
                ),
            ]
        )

    amplitudes = [_item_amplitude(item) for item, _channel, _start, _end in scheduled]
    loudest = max((value for value in amplitudes if math.isfinite(value)), default=0.0)
    absolute_events: list[tuple[int, int, Any]] = []
    maximum_rounding_error_cents = 0.0
    ticks_per_second = ticks_per_beat * tempo_bpm / 60.0
    for (item, channel, start_s, end_s), amplitude_db in zip(
        scheduled, amplitudes, strict=True
    ):
        frequency = _item_frequency(item)
        # MIDI note numbers are physically anchored to A4=440 Hz unless a
        # receiver-specific master-tuning message is used. Pitch bend therefore
        # represents the measured frequency against 440, independent of the
        # analytical A4 reference used for naming and notation.
        exact_midi = frequency_to_midi(frequency, 440.0)
        base_note = min(127, max(0, round(exact_midi)))
        offset_semitones = exact_midi - base_note
        limited_offset = min(
            bend_range_semitones, max(-bend_range_semitones, offset_semitones)
        )
        if not math.isclose(offset_semitones, limited_offset, abs_tol=1e-12):
            warnings.append(
                f"{frequency:.9g} Hz exceeds the configured bend range and was approximated."
            )
        bend = round(limited_offset / bend_range_semitones * 8192.0)
        bend = min(8191, max(-8192, bend))
        represented_midi = base_note + bend * bend_range_semitones / 8192.0
        error_cents = abs(exact_midi - represented_midi) * 100.0
        maximum_rounding_error_cents = max(maximum_rounding_error_cents, error_cents)

        if not math.isfinite(amplitude_db):
            amplitude_db = loudest - 60.0
        velocity = max(1, min(127, round(127.0 + (amplitude_db - loudest) * 2.1)))
        start_tick = max(0, round(start_s * ticks_per_second))
        end_tick = max(start_tick + 1, round(end_s * ticks_per_second))
        absolute_events.extend(
            [
                (start_tick, 2, mido.Message("pitchwheel", channel=channel, pitch=bend)),
                (
                    start_tick,
                    3,
                    mido.Message(
                        "note_on", channel=channel, note=base_note, velocity=velocity
                    ),
                ),
                (
                    end_tick,
                    0,
                    mido.Message("note_off", channel=channel, note=base_note, velocity=0),
                ),
                (end_tick, 1, mido.Message("pitchwheel", channel=channel, pitch=0)),
            ]
        )

    previous_tick = 0
    for tick, _order, message in sorted(absolute_events, key=lambda event: (event[0], event[1])):
        message.time = tick - previous_tick
        previous_tick = tick
        track.append(message)
    track.append(mido.MetaMessage("end_of_track", time=0))
    midi_file.save(output_path)

    if maximum_rounding_error_cents > 1e-9:
        warnings.append(
            "Fourteen-bit MIDI pitch bend cannot encode every frequency exactly; "
            f"maximum bend rounding error is {maximum_rounding_error_cents:.6f} cents. "
            "Use the CSV or JSON export for exact values."
        )
    return warnings


SHARP_XML_PITCHES = (
    ("C", 0.0),
    ("C", 1.0),
    ("D", 0.0),
    ("D", 1.0),
    ("E", 0.0),
    ("F", 0.0),
    ("F", 1.0),
    ("G", 0.0),
    ("G", 1.0),
    ("A", 0.0),
    ("A", 1.0),
    ("B", 0.0),
)
FLAT_XML_PITCHES = (
    ("C", 0.0),
    ("D", -1.0),
    ("D", 0.0),
    ("E", -1.0),
    ("E", 0.0),
    ("F", 0.0),
    ("G", -1.0),
    ("G", 0.0),
    ("A", -1.0),
    ("A", 0.0),
    ("B", -1.0),
    ("B", 0.0),
)


def export_musicxml(
    path: PathLike | AnalysisResult | Iterable[PitchItem],
    pitches: AnalysisResult | Iterable[PitchItem] | PathLike,
    *,
    tuning: TuningSettings | None = None,
    title: str = "Spectral pitch stack",
) -> Path:
    """Write a basic one-measure pitch stack with exact-Hz annotations."""

    output_path, value = _path_and_payload(path, pitches)
    output_path = _prepare_path(output_path)
    tuning = tuning or (value.tuning if isinstance(value, AnalysisResult) else TuningSettings())
    items = [item for item in _items_from_payload(value) if _item_frequency(item) > 0]

    root = ET.Element("score-partwise", version="4.0")
    work = ET.SubElement(root, "work")
    ET.SubElement(work, "work-title").text = title
    identification = ET.SubElement(root, "identification")
    encoding = ET.SubElement(identification, "encoding")
    ET.SubElement(encoding, "software").text = "Spectral Workbench"
    part_list = ET.SubElement(root, "part-list")
    score_part = ET.SubElement(part_list, "score-part", id="P1")
    ET.SubElement(score_part, "part-name").text = "Spectrum"
    part = ET.SubElement(root, "part", id="P1")
    measure = ET.SubElement(part, "measure", number="1")
    attributes = ET.SubElement(measure, "attributes")
    ET.SubElement(attributes, "divisions").text = "1"
    time = ET.SubElement(attributes, "time")
    ET.SubElement(time, "beats").text = "4"
    ET.SubElement(time, "beat-type").text = "4"
    clef = ET.SubElement(attributes, "clef")
    ET.SubElement(clef, "sign").text = "G"
    ET.SubElement(clef, "line").text = "2"

    if not items:
        note = ET.SubElement(measure, "note")
        ET.SubElement(note, "rest")
        ET.SubElement(note, "duration").text = "4"
        ET.SubElement(note, "type").text = "whole"

    xml_names = FLAT_XML_PITCHES if tuning.spelling == PitchSpelling.FLATS else SHARP_XML_PITCHES
    for index, item in enumerate(sorted(items, key=_item_frequency)):
        frequency = _item_frequency(item)
        exact_midi = frequency_to_midi(frequency, tuning.reference_frequency)
        nearest_note = round(exact_midi)
        nearest_frequency = midi_to_frequency(nearest_note, tuning.reference_frequency)
        deviation_cents = cents_between(frequency, nearest_frequency)
        step, base_alter = xml_names[nearest_note % 12]
        fractional_alter = base_alter + deviation_cents / 100.0

        note = ET.SubElement(measure, "note")
        if index:
            ET.SubElement(note, "chord")
        pitch = ET.SubElement(note, "pitch")
        ET.SubElement(pitch, "step").text = step
        if not math.isclose(fractional_alter, 0.0, abs_tol=1e-12):
            ET.SubElement(pitch, "alter").text = f"{fractional_alter:.8f}".rstrip("0").rstrip(".")
        ET.SubElement(pitch, "octave").text = str(nearest_note // 12 - 1)
        ET.SubElement(note, "duration").text = "4"
        ET.SubElement(note, "type").text = "whole"

        lyric = ET.SubElement(note, "lyric", number="1")
        annotation = f"{frequency:.12g} Hz ({deviation_cents:+.6f} cents from 12-TET)"
        label_override = getattr(item, "label_override", None)
        if label_override:
            annotation = f"{label_override}; {annotation}"
        if isinstance(item, ReducedPitch):
            annotation += f"; original {item.original_frequency_hz:.12g} Hz"
            if item.operations:
                annotation += "; " + "; ".join(item.operations)
        ET.SubElement(lyric, "text").text = annotation

    ET.indent(root, space="  ")
    tree = ET.ElementTree(root)
    tree.write(output_path, encoding="utf-8", xml_declaration=True)
    return output_path


def export_wav(
    path: PathLike | AudioData | np.ndarray,
    audio: AudioData | np.ndarray | PathLike,
    sample_rate: int | None = None,
    *,
    normalize: bool = False,
    target_peak: float = 0.95,
    subtype: str = "FLOAT",
) -> Path:
    """Write finite float audio through SoundFile as a WAV container."""

    try:
        import soundfile as sf
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise RuntimeError("WAV export requires the 'soundfile' package") from exc

    output_path, value = _path_and_payload(path, audio)
    output_path = _prepare_path(output_path)
    if isinstance(value, AudioData):
        data = np.asarray(value.samples, dtype=np.float32)
        resolved_sample_rate = value.sample_rate if sample_rate is None else sample_rate
    else:
        data = np.asarray(value, dtype=np.float32)
        resolved_sample_rate = sample_rate
    if data.ndim not in (1, 2) or data.size == 0:
        raise ValueError("WAV audio must contain mono or multichannel samples")
    if resolved_sample_rate is None or resolved_sample_rate <= 0:
        raise ValueError("A positive sample rate is required")
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    if normalize:
        data = normalize_audio(data, target_peak)
    else:
        data = np.ascontiguousarray(np.clip(data, -1.0, 1.0), dtype=np.float32)
    sf.write(output_path, data, resolved_sample_rate, format="WAV", subtype=subtype)
    return output_path


# Friendly/legacy names for orchestration code.
export_complete_json = export_json
export_text = export_pitch_list
write_csv = export_csv
write_json = export_json
write_midi = export_midi
write_musicxml = export_musicxml
write_pitch_list = export_pitch_list
write_wav = export_wav


__all__ = [
    "CSV_FIELDS",
    "analysis_to_dict",
    "export_complete_json",
    "export_csv",
    "export_json",
    "export_midi",
    "export_musicxml",
    "export_pitch_list",
    "export_text",
    "export_wav",
    "to_json_data",
    "write_csv",
    "write_json",
    "write_midi",
    "write_musicxml",
    "write_pitch_list",
    "write_wav",
]
