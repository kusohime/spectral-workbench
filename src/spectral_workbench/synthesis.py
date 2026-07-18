"""Small, deterministic additive synthesizers for analysis auditioning."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray

from .models import InferredNote, NoteEvent, PartialTrack, ReducedPitch, SpectralPeak

AudioArray = NDArray[np.float32]
StaticPartial = SpectralPeak | ReducedPitch | InferredNote | NoteEvent | tuple[float, float]


def db_to_amplitude(decibels: float) -> float:
    """Convert an amplitude in dBFS to a linear scalar."""

    if math.isnan(decibels):
        return 0.0
    if decibels == -math.inf:
        return 0.0
    return 10.0 ** (decibels / 20.0)


def normalize_audio(samples: np.ndarray, target_peak: float = 0.95) -> AudioArray:
    """Return finite contiguous float32 audio normalized to ``target_peak``.

    Silence remains silence.  A copy is always returned so callers can safely
    audition a normalized result without changing a synthesis or source buffer.
    """

    if not math.isfinite(target_peak) or not 0 < target_peak <= 1:
        raise ValueError("Target peak must be greater than zero and at most one")
    data = np.asarray(samples, dtype=np.float64)
    if data.ndim not in (1, 2):
        raise ValueError("Audio must be a mono or multichannel array")
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    if peak > 0:
        data = data * (target_peak / peak)
    return np.ascontiguousarray(data, dtype=np.float32)


def _fade_envelope(frame_count: int, sample_rate: int, fade_s: float) -> np.ndarray:
    envelope = np.ones(frame_count, dtype=np.float64)
    fade_frames = min(int(round(max(0.0, fade_s) * sample_rate)), frame_count // 2)
    if fade_frames:
        ramp = np.linspace(0.0, 1.0, fade_frames, endpoint=False, dtype=np.float64)
        envelope[:fade_frames] *= ramp
        envelope[-fade_frames:] *= ramp[::-1]
    return envelope


def _static_values(partial: StaticPartial) -> tuple[float, float] | None:
    if isinstance(partial, SpectralPeak):
        if partial.muted:
            return None
        return float(partial.frequency_hz), float(partial.amplitude_db)
    if isinstance(partial, ReducedPitch):
        return float(partial.transformed_frequency_hz), float(partial.amplitude_db)
    if isinstance(partial, InferredNote):
        if partial.muted or not partial.visible:
            return None
        return float(partial.frequency_hz), float(partial.amplitude_db)
    if isinstance(partial, NoteEvent):
        if partial.muted or not partial.visible:
            return None
        return float(partial.average_frequency_hz), float(partial.amplitude_db)
    if isinstance(partial, Sequence) and not isinstance(partial, (str, bytes)):
        if len(partial) != 2:
            raise ValueError("Static partial tuples must contain frequency and amplitude dB")
        return float(partial[0]), float(partial[1])
    raise TypeError(f"Unsupported static partial: {type(partial).__name__}")


def synthesize_peaks(
    peaks: Iterable[StaticPartial],
    duration_s: float = 1.0,
    sample_rate: int = 48_000,
    *,
    normalize: bool = True,
    target_peak: float = 0.95,
    fade_s: float = 0.01,
    initial_phase: float = 0.0,
) -> AudioArray:
    """Additively synthesize a static peak or reduced-pitch collection.

    Frequencies at or above Nyquist are ignored.  Amplitudes are interpreted as
    dBFS; normalization is a final listening convenience and does not alter any
    analysis object.
    """

    if not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("Synthesis duration must be positive")
    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive")
    if not math.isfinite(fade_s) or fade_s < 0:
        raise ValueError("Fade duration cannot be negative")

    frame_count = max(1, int(round(duration_s * sample_rate)))
    time = np.arange(frame_count, dtype=np.float64) / sample_rate
    output = np.zeros(frame_count, dtype=np.float64)
    nyquist = sample_rate / 2.0

    for partial in peaks:
        values = _static_values(partial)
        if values is None:
            continue
        frequency, amplitude_db = values
        if not math.isfinite(frequency) or not 0 < frequency < nyquist:
            continue
        amplitude = db_to_amplitude(amplitude_db)
        if not math.isfinite(amplitude) or amplitude <= 0:
            continue
        output += amplitude * np.sin(initial_phase + 2.0 * np.pi * frequency * time)

    output *= _fade_envelope(frame_count, sample_rate, fade_s)
    if normalize:
        return normalize_audio(output, target_peak)
    return np.ascontiguousarray(output, dtype=np.float32)


def _unique_track_points(track: PartialTrack) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = sorted(
        (
            (float(point.time_s), float(point.frequency_hz), float(point.amplitude_db))
            for point in track.points
            if math.isfinite(point.time_s)
            and math.isfinite(point.frequency_hz)
            and point.frequency_hz > 0
            and not math.isnan(point.amplitude_db)
        ),
        key=lambda value: value[0],
    )
    if not valid:
        return (np.array([]), np.array([]), np.array([]))

    # Tracking/editing can leave two points at the same time.  The later point
    # is canonical and makes interpolation strictly monotonic.
    unique: dict[float, tuple[float, float]] = {}
    for time_s, frequency, amplitude_db in valid:
        unique[time_s] = (frequency, amplitude_db)
    times = np.fromiter(unique.keys(), dtype=np.float64)
    frequencies = np.fromiter((value[0] for value in unique.values()), dtype=np.float64)
    amplitudes = np.fromiter((value[1] for value in unique.values()), dtype=np.float64)
    return times, frequencies, amplitudes


def _integrated_cycles(
    sample_times: np.ndarray, point_times: np.ndarray, frequencies: np.ndarray
) -> np.ndarray:
    """Exact integral of a piecewise-linear frequency envelope."""

    if point_times.size == 1:
        return (sample_times - point_times[0]) * frequencies[0]

    segment_durations = np.diff(point_times)
    segment_cycles = segment_durations * (frequencies[:-1] + frequencies[1:]) * 0.5
    cumulative = np.concatenate(([0.0], np.cumsum(segment_cycles)))
    segment = np.searchsorted(point_times, sample_times, side="right") - 1
    segment = np.clip(segment, 0, point_times.size - 2)
    offset = sample_times - point_times[segment]
    slopes = np.diff(frequencies) / segment_durations
    return (
        cumulative[segment]
        + frequencies[segment] * offset
        + 0.5 * slopes[segment] * offset**2
    )


def synthesize_tracks(
    tracks: Iterable[PartialTrack],
    sample_rate: int = 48_000,
    *,
    start_time: float | None = None,
    end_time: float | None = None,
    duration_s: float | None = None,
    normalize: bool = True,
    target_peak: float = 0.95,
    fade_s: float = 0.005,
    initial_phase: float = 0.0,
    include_muted: bool = False,
    marked_only: bool = False,
) -> AudioArray:
    """Synthesize time-varying tracks with phase-continuous frequency ramps.

    Frequency and dB amplitude are linearly interpolated between measured
    points.  Phase is obtained from the exact integral of that piecewise-linear
    frequency curve, so it is never reset at a tracking point.  By default the
    output retains the source timeline from zero to the final track point.
    """

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive")
    if not math.isfinite(fade_s) or fade_s < 0:
        raise ValueError("Fade duration cannot be negative")
    track_list = list(tracks)
    point_sets = [(track, *_unique_track_points(track)) for track in track_list]
    point_sets = [item for item in point_sets if item[1].size]

    if start_time is None:
        start_time = min(
            0.0,
            min(
                (
                    item[1][0] - max(item[0].duration_s, 0.05) / 2.0
                    if item[1].size == 1
                    else item[1][0]
                    for item in point_sets
                ),
                default=0.0,
            ),
        )
    if duration_s is not None:
        if not math.isfinite(duration_s) or duration_s <= 0:
            raise ValueError("Synthesis duration must be positive")
        if end_time is not None:
            raise ValueError("Specify either end_time or duration_s, not both")
        end_time = start_time + duration_s
    if end_time is None:
        end_time = max(
            (
                item[1][-1] + max(item[0].duration_s, 0.05) / 2.0
                if item[1].size == 1
                else item[1][-1]
                for item in point_sets
            ),
            default=start_time,
        )
    if not math.isfinite(start_time) or not math.isfinite(end_time) or end_time <= start_time:
        if not point_sets and end_time == start_time:
            return np.zeros(0, dtype=np.float32)
        raise ValueError("Synthesis time range is invalid")

    frame_count = max(1, int(round((end_time - start_time) * sample_rate)))
    absolute_times = start_time + np.arange(frame_count, dtype=np.float64) / sample_rate
    output = np.zeros(frame_count, dtype=np.float64)
    nyquist = sample_rate / 2.0

    for track, point_times, frequencies, amplitudes_db in point_sets:
        if track.muted and not include_muted:
            continue
        if marked_only and not track.marked_for_export:
            continue
        if point_times.size == 1:
            half_duration = max(track.duration_s, 0.05) / 2.0
            active = (
                (absolute_times >= point_times[0] - half_duration)
                & (absolute_times <= point_times[0] + half_duration)
            )
        else:
            active = (absolute_times >= point_times[0]) & (absolute_times <= point_times[-1])
        indices = np.flatnonzero(active)
        if not indices.size:
            continue
        times = absolute_times[indices]
        interpolated_frequency = np.interp(times, point_times, frequencies)
        valid_frequency = (interpolated_frequency > 0) & (interpolated_frequency < nyquist)
        amplitude_db = np.interp(times, point_times, amplitudes_db)
        amplitude = np.power(10.0, amplitude_db / 20.0)
        amplitude = np.nan_to_num(amplitude, nan=0.0, posinf=0.0, neginf=0.0)
        amplitude *= valid_frequency
        phase = initial_phase + 2.0 * np.pi * _integrated_cycles(
            times, point_times, frequencies
        )
        partial = amplitude * np.sin(phase)
        partial *= _fade_envelope(indices.size, sample_rate, fade_s)
        output[indices] += partial

    if normalize:
        return normalize_audio(output, target_peak)
    return np.ascontiguousarray(output, dtype=np.float32)


def synthesize_note_events(
    events: Iterable[NoteEvent],
    sample_rate: int = 48_000,
    *,
    start_time: float | None = None,
    end_time: float | None = None,
    normalize: bool = True,
    target_peak: float = 0.95,
    fade_s: float = 0.008,
    include_muted: bool = False,
    marked_only: bool = False,
) -> AudioArray:
    """Render derived monophonic note events on their source timeline."""

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive")
    if fade_s < 0 or not math.isfinite(fade_s):
        raise ValueError("Fade duration cannot be negative")
    event_list = [
        event
        for event in events
        if event.visible
        and (include_muted or not event.muted)
        and (not marked_only or event.marked_for_export)
        and event.average_frequency_hz > 0
        and event.end_time > event.start_time
    ]
    if start_time is None:
        start_time = min(0.0, min((event.start_time for event in event_list), default=0.0))
    if end_time is None:
        end_time = max((event.end_time for event in event_list), default=start_time)
    if end_time <= start_time:
        return np.zeros(0, dtype=np.float32)

    frame_count = max(1, int(round((end_time - start_time) * sample_rate)))
    absolute_times = start_time + np.arange(frame_count, dtype=np.float64) / sample_rate
    output = np.zeros(frame_count, dtype=np.float64)
    nyquist = sample_rate / 2.0
    for event in event_list:
        frequency = event.average_frequency_hz
        if not math.isfinite(frequency) or frequency >= nyquist:
            continue
        indices = np.flatnonzero(
            (absolute_times >= event.start_time) & (absolute_times < event.end_time)
        )
        if not indices.size:
            continue
        time = absolute_times[indices] - event.start_time
        partial = db_to_amplitude(event.amplitude_db) * np.sin(2.0 * np.pi * frequency * time)
        partial *= _fade_envelope(indices.size, sample_rate, fade_s)
        output[indices] += partial
    if normalize:
        return normalize_audio(output, target_peak)
    return np.ascontiguousarray(output, dtype=np.float32)


# Service-layer friendly aliases.
synthesize_peak_collection = synthesize_peaks
resynthesize_peaks = synthesize_peaks
resynthesize_tracks = synthesize_tracks


__all__ = [
    "AudioArray",
    "StaticPartial",
    "db_to_amplitude",
    "normalize_audio",
    "resynthesize_peaks",
    "resynthesize_tracks",
    "synthesize_peak_collection",
    "synthesize_peaks",
    "synthesize_note_events",
    "synthesize_tracks",
]
