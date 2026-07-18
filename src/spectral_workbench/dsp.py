from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d, percentile_filter
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks, get_window

from .models import (
    AnalysisMode,
    AnalysisResult,
    AnalysisSettings,
    AudioData,
    FundamentalCandidate,
    InferredNote,
    MonophonicPoint,
    NoteEvent,
    PartialPoint,
    PartialTrack,
    SpectralPeak,
    SpectrogramData,
    TuningSettings,
)
from .pitch import cents_between, describe_frequency, frequency_to_midi, quantize_frequency

EPSILON = 1e-12


def _frame_signal(signal: NDArray[np.floating], window_size: int, hop_size: int) -> NDArray:
    signal = np.asarray(signal, dtype=np.float64)
    if len(signal) <= window_size:
        frame_count = 1
    else:
        frame_count = 1 + math.ceil((len(signal) - window_size) / hop_size)
    required = (frame_count - 1) * hop_size + window_size
    if required > len(signal):
        signal = np.pad(signal, (0, required - len(signal)))
    strides = (signal.strides[0] * hop_size, signal.strides[0])
    return np.lib.stride_tricks.as_strided(
        signal, shape=(frame_count, window_size), strides=strides, writeable=False
    ).copy()


def compute_spectrogram(
    samples: NDArray[np.floating],
    sample_rate: int,
    settings: AnalysisSettings,
    start_time: float = 0.0,
    end_time: float | None = None,
) -> SpectrogramData:
    """Compute an amplitude-calibrated Hann STFT without modifying source audio."""
    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive")
    settings.validate(sample_rate)
    mono = np.asarray(samples, dtype=np.float64).reshape(-1)
    start_sample = max(0, min(len(mono), round(start_time * sample_rate)))
    if end_time is None:
        end_sample = len(mono)
    else:
        end_sample = max(start_sample + 1, min(len(mono), round(end_time * sample_rate)))
    segment = mono[start_sample:end_sample]
    if not len(segment):
        raise ValueError("The selected audio region is empty")

    frames = _frame_signal(segment, settings.window_size, settings.hop_size)
    window = get_window("hann", settings.window_size, fftbins=True).astype(np.float64)
    fft_size = settings.window_size * 2
    spectrum = np.fft.rfft(frames * window[None, :], n=fft_size, axis=1)
    magnitude = 2.0 * np.abs(spectrum) / max(np.sum(window), EPSILON)
    magnitude[:, 0] *= 0.5
    if fft_size % 2 == 0:
        magnitude[:, -1] *= 0.5
    magnitude_db = 20.0 * np.log10(np.maximum(magnitude, EPSILON))
    if settings.smoothing > 0 and magnitude_db.shape[0] > 2:
        sigma = min(4.0, float(settings.smoothing) * 3.0)
        magnitude_db = gaussian_filter1d(magnitude_db, sigma=sigma, axis=0, mode="nearest")

    frequencies = np.fft.rfftfreq(fft_size, 1.0 / sample_rate)
    frame_starts = np.arange(frames.shape[0]) * settings.hop_size + start_sample
    times = (frame_starts + settings.window_size / 2.0) / sample_rate
    return SpectrogramData(
        times=np.asarray(times, dtype=np.float64),
        frequencies=np.asarray(frequencies, dtype=np.float64),
        magnitude_db=np.asarray(magnitude_db.T, dtype=np.float32),
        window_size=settings.window_size,
        hop_size=settings.hop_size,
    )


def _quadratic_peak(y: NDArray[np.floating], index: int) -> tuple[float, float]:
    if index <= 0 or index >= len(y) - 1:
        return float(index), float(y[index])
    left, center, right = (float(y[index - 1]), float(y[index]), float(y[index + 1]))
    denominator = left - 2.0 * center + right
    if abs(denominator) < EPSILON:
        return float(index), center
    delta = float(np.clip(0.5 * (left - right) / denominator, -0.5, 0.5))
    height = center - 0.25 * (left - right) * delta
    return index + delta, height


def _detect_vector_peaks(
    frequencies: NDArray[np.floating],
    values_db: NDArray[np.floating],
    frame_index: int,
    time_s: float,
    settings: AnalysisSettings,
    tuning: TuningSettings,
) -> list[SpectralPeak]:
    valid = (frequencies >= settings.min_frequency) & (frequencies <= settings.max_frequency)
    indices = np.flatnonzero(valid)
    if len(indices) < 3:
        return []
    first, last = int(indices[0]), int(indices[-1])
    data = np.asarray(values_db[first : last + 1], dtype=np.float64)
    floor_size = min(101, max(11, (len(data) // 30) | 1))
    local_noise = percentile_filter(
        data, percentile=settings.noise_percentile, size=floor_size, mode="nearest"
    )
    required_height = np.maximum(
        settings.amplitude_threshold_db, local_noise + settings.noise_margin_db
    )
    local_indices, properties = find_peaks(
        data,
        height=required_height,
        prominence=max(0.0, settings.peak_prominence_db),
    )
    prominences = properties.get("prominences", np.zeros(len(local_indices)))
    peaks: list[SpectralPeak] = []
    bin_width = float(frequencies[1] - frequencies[0])
    for local_index, prominence in zip(local_indices, prominences, strict=True):
        absolute_index = first + int(local_index)
        interpolated_bin, interpolated_db = _quadratic_peak(values_db, absolute_index)
        frequency = interpolated_bin * bin_width
        noise = float(local_noise[local_index])
        snr = interpolated_db - noise
        confidence = float(
            np.clip(
                0.15
                + 0.50 * (snr - settings.noise_margin_db) / 30.0
                + 0.35 * float(prominence) / 18.0,
                0.0,
                1.0,
            )
        )
        peak = SpectralPeak(
            frame_index=frame_index,
            time_s=time_s,
            frequency_hz=float(frequency),
            amplitude_db=float(interpolated_db),
            confidence=confidence,
        )
        peak.pitch = describe_frequency(peak.frequency_hz, tuning)
        peaks.append(peak)

    peaks.sort(key=lambda item: item.amplitude_db, reverse=True)
    peaks = peaks[: settings.max_partials]
    peaks.sort(key=lambda item: item.frequency_hz)
    return peaks


def detect_frame_peaks(
    spectrogram: SpectrogramData,
    frame_index: int,
    settings: AnalysisSettings,
    tuning: TuningSettings | None = None,
) -> list[SpectralPeak]:
    tuning = tuning or TuningSettings()
    if not 0 <= frame_index < spectrogram.magnitude_db.shape[1]:
        raise IndexError("Spectrogram frame index is out of range")
    return _detect_vector_peaks(
        spectrogram.frequencies,
        spectrogram.magnitude_db[:, frame_index],
        frame_index,
        float(spectrogram.times[frame_index]),
        settings,
        tuning,
    )


def detect_all_peaks(
    spectrogram: SpectrogramData,
    settings: AnalysisSettings,
    tuning: TuningSettings | None = None,
) -> list[SpectralPeak]:
    tuning = tuning or TuningSettings()
    peaks: list[SpectralPeak] = []
    for frame_index in range(spectrogram.magnitude_db.shape[1]):
        peaks.extend(detect_frame_peaks(spectrogram, frame_index, settings, tuning))
    return peaks


def average_spectrum(
    spectrogram: SpectrogramData, start_time: float, end_time: float
) -> tuple[NDArray[np.float64], float]:
    """Power-average a time range, returning dB values and representative time."""
    if end_time < start_time:
        start_time, end_time = end_time, start_time
    mask = (spectrogram.times >= start_time) & (spectrogram.times <= end_time)
    if not np.any(mask):
        index = int(np.argmin(np.abs(spectrogram.times - (start_time + end_time) / 2.0)))
        return np.asarray(spectrogram.magnitude_db[:, index], dtype=np.float64), float(
            spectrogram.times[index]
        )
    power = 10.0 ** (np.asarray(spectrogram.magnitude_db[:, mask], dtype=np.float64) / 10.0)
    averaged = 10.0 * np.log10(np.maximum(np.mean(power, axis=1), EPSILON))
    return averaged, float(np.mean(spectrogram.times[mask]))


def detect_average_peaks(
    spectrogram: SpectrogramData,
    start_time: float,
    end_time: float,
    settings: AnalysisSettings,
    tuning: TuningSettings | None = None,
) -> list[SpectralPeak]:
    tuning = tuning or TuningSettings()
    averaged, representative_time = average_spectrum(spectrogram, start_time, end_time)
    return _detect_vector_peaks(
        spectrogram.frequencies,
        averaged,
        -1,
        representative_time,
        settings,
        tuning,
    )


def _track_summary(
    track: PartialTrack, settings: AnalysisSettings, nominal_hop_seconds: float
) -> None:
    if not track.points:
        return
    frequencies = np.asarray([point.frequency_hz for point in track.points], dtype=float)
    amplitudes = np.asarray([point.amplitude_db for point in track.points], dtype=float)
    confidences = np.asarray([point.confidence for point in track.points], dtype=float)
    weights = np.maximum(10.0 ** (amplitudes / 20.0), EPSILON)
    track.average_frequency_hz = float(np.sum(frequencies * weights) / np.sum(weights))
    track.average_amplitude_db = float(np.mean(amplitudes))
    track.duration_s = max(
        nominal_hop_seconds,
        track.points[-1].time_s - track.points[0].time_s + nominal_hop_seconds,
    )
    cents = 1_200.0 * np.log2(np.maximum(frequencies, EPSILON) / track.average_frequency_hz)
    median_cents = float(np.median(cents))
    mad_cents = float(np.median(np.abs(cents - median_cents)))
    stationarity = math.exp(-mad_cents / 35.0)
    span_frames = max(1, track.points[-1].frame_index - track.points[0].frame_index + 1)
    coverage = min(1.0, len(track.points) / span_frames)
    duration_score = min(1.0, track.duration_s / max(settings.minimum_partial_duration, 1e-6))
    track.frequency_stability = float(
        np.clip(0.60 * stationarity + 0.25 * coverage + 0.15 * duration_score, 0.0, 1.0)
    )
    track.confidence = float(
        np.clip(0.55 * np.mean(confidences) + 0.25 * coverage + 0.20 * duration_score, 0, 1)
    )


def track_partials(
    peaks: Sequence[SpectralPeak],
    settings: AnalysisSettings,
    hop_seconds: float,
) -> list[PartialTrack]:
    """Link measured peaks using a gated, predictive frame-to-frame assignment."""
    by_frame: dict[int, list[SpectralPeak]] = defaultdict(list)
    for peak in peaks:
        if peak.frame_index >= 0:
            by_frame[peak.frame_index].append(peak)
    if not by_frame:
        return []

    tracks: list[PartialTrack] = []
    active: dict[str, PartialTrack] = {}
    peak_lookup = {peak.id: peak for peak in peaks}
    first_frame, last_frame = min(by_frame), max(by_frame)

    for frame_index in range(first_frame, last_frame + 1):
        current = by_frame.get(frame_index, [])
        candidates = [
            track
            for track in active.values()
            if frame_index - track.points[-1].frame_index <= settings.track_max_gap_frames + 1
        ]
        assignments: list[tuple[int, int]] = []
        if candidates and current:
            costs = np.full((len(candidates), len(current)), 1e6, dtype=float)
            for row, track in enumerate(candidates):
                last_point = track.points[-1]
                gap = frame_index - last_point.frame_index
                predicted = last_point.frequency_hz
                if len(track.points) >= 2:
                    before = track.points[-2]
                    frame_delta = max(1, last_point.frame_index - before.frame_index)
                    predicted += (
                        last_point.frequency_hz - before.frequency_hz
                    ) / frame_delta * gap
                predicted = max(predicted, EPSILON)
                for column, peak in enumerate(current):
                    distance_cents = abs(cents_between(peak.frequency_hz, predicted))
                    amplitude_delta = abs(peak.amplitude_db - last_point.amplitude_db)
                    cents_gate = settings.track_frequency_tolerance_cents * (1.0 + 0.25 * (gap - 1))
                    amp_gate = settings.track_amplitude_tolerance_db * (1.0 + 0.25 * (gap - 1))
                    if distance_cents <= cents_gate and amplitude_delta <= amp_gate:
                        costs[row, column] = (
                            0.72 * distance_cents / max(cents_gate, 1.0)
                            + 0.23 * amplitude_delta / max(amp_gate, 1.0)
                            + 0.05 * (gap - 1)
                        )
            rows, columns = linear_sum_assignment(costs)
            assignments = [
                (int(row), int(column))
                for row, column in zip(rows, columns, strict=True)
                if costs[row, column] < 1e5
            ]

        matched_peaks: set[int] = set()
        for row, column in assignments:
            track = candidates[row]
            peak = current[column]
            track.points.append(
                PartialPoint(
                    frame_index=peak.frame_index,
                    time_s=peak.time_s,
                    frequency_hz=peak.frequency_hz,
                    amplitude_db=peak.amplitude_db,
                    confidence=peak.confidence,
                    peak_id=peak.id,
                )
            )
            peak.track_id = track.id
            matched_peaks.add(column)

        for column, peak in enumerate(current):
            if column in matched_peaks:
                continue
            track = PartialTrack(
                points=[
                    PartialPoint(
                        frame_index=peak.frame_index,
                        time_s=peak.time_s,
                        frequency_hz=peak.frequency_hz,
                        amplitude_db=peak.amplitude_db,
                        confidence=peak.confidence,
                        peak_id=peak.id,
                    )
                ]
            )
            peak.track_id = track.id
            tracks.append(track)
            active[track.id] = track

        stale_ids = [
            track_id
            for track_id, track in active.items()
            if frame_index - track.points[-1].frame_index > settings.track_max_gap_frames + 1
        ]
        for track_id in stale_ids:
            active.pop(track_id, None)

    for track in tracks:
        _track_summary(track, settings, hop_seconds)
        for point in track.points:
            if point.peak_id and point.peak_id in peak_lookup:
                peak = peak_lookup[point.peak_id]
                peak.stability = track.frequency_stability
                peak.duration_s = track.duration_s

    if not settings.include_transients:
        tracks = [track for track in tracks if track.duration_s >= settings.minimum_partial_duration]
    if settings.suppress_unstable:
        tracks = [
            track
            for track in tracks
            if track.duration_s >= settings.minimum_partial_duration
            and track.frequency_stability >= 0.35
        ]
    retained_track_ids = {track.id for track in tracks}
    for peak in peaks:
        if peak.track_id not in retained_track_ids:
            peak.track_id = None
    tracks.sort(key=lambda item: (item.average_amplitude_db, item.duration_s), reverse=True)
    return tracks


def _representative_peaks(tracks: Sequence[PartialTrack]) -> list[SpectralPeak]:
    representatives: list[SpectralPeak] = []
    for track in tracks:
        peak = SpectralPeak(
            frame_index=-1,
            time_s=(track.start_time + track.end_time) / 2.0,
            frequency_hz=track.average_frequency_hz,
            amplitude_db=track.average_amplitude_db,
            confidence=track.confidence,
            stability=track.frequency_stability,
            duration_s=track.duration_s,
            track_id=track.id,
        )
        representatives.append(peak)
    return representatives


def estimate_fundamentals(
    peaks: Sequence[SpectralPeak], settings: AnalysisSettings, limit: int = 5
) -> list[FundamentalCandidate]:
    """Return harmonic-sieve F0 hypotheses without relabelling measured peaks."""
    usable = [
        peak
        for peak in peaks
        if settings.min_frequency <= peak.frequency_hz <= settings.max_frequency
        and peak.amplitude_db >= settings.amplitude_threshold_db
    ]
    usable.sort(key=lambda item: item.amplitude_db, reverse=True)
    usable = usable[: max(24, settings.max_partials)]
    if not usable:
        return []
    frequencies = np.asarray(sorted(peak.frequency_hz for peak in usable), dtype=float)
    peak_by_frequency = sorted(usable, key=lambda item: item.frequency_hz)
    strongest = max(peak.amplitude_db for peak in usable)
    weights = np.asarray(
        [10.0 ** ((peak.amplitude_db - strongest) / 20.0) for peak in peak_by_frequency],
        dtype=float,
    )
    candidate_values: list[float] = []
    for peak in usable[: min(len(usable), 32)]:
        for harmonic in range(1, settings.f0_max_harmonic + 1):
            candidate = peak.frequency_hz / harmonic
            if settings.f0_min_frequency <= candidate <= settings.f0_max_frequency:
                candidate_values.append(candidate)
    candidate_values.sort()
    clustered: list[float] = []
    for candidate in candidate_values:
        if not clustered or abs(cents_between(candidate, clustered[-1])) > 18.0:
            clustered.append(candidate)
        else:
            clustered[-1] = math.sqrt(clustered[-1] * candidate)

    scored: list[FundamentalCandidate] = []
    total_weight = float(np.sum(weights)) + EPSILON
    for candidate in clustered:
        score = 0.0
        support = 0
        has_low_harmonic = False
        for harmonic in range(1, settings.f0_max_harmonic + 1):
            expected = candidate * harmonic
            if expected > settings.max_frequency:
                break
            insertion = int(np.searchsorted(frequencies, expected))
            choices = [index for index in (insertion - 1, insertion) if 0 <= index < len(frequencies)]
            if not choices:
                continue
            nearest = min(choices, key=lambda index: abs(frequencies[index] - expected))
            distance = abs(cents_between(float(frequencies[nearest]), expected))
            if distance <= settings.f0_harmonic_tolerance_cents:
                closeness = 1.0 - distance / settings.f0_harmonic_tolerance_cents
                score += weights[nearest] * closeness / math.sqrt(harmonic)
                support += 1
                has_low_harmonic |= harmonic <= 2
        if support == 0:
            continue
        score *= 1.0 + 0.08 * min(support, 8)
        if not has_low_harmonic:
            score *= 0.72
        confidence = float(np.clip(score / (0.55 * total_weight + score), 0.0, 1.0))
        scored.append(
            FundamentalCandidate(
                frequency_hz=float(candidate),
                confidence=confidence,
                supporting_harmonics=support,
                score=float(score),
            )
        )
    scored.sort(key=lambda item: (item.score, item.supporting_harmonics), reverse=True)
    distinct: list[FundamentalCandidate] = []
    for candidate in scored:
        if all(abs(cents_between(candidate.frequency_hz, kept.frequency_hz)) > 35 for kept in distinct):
            distinct.append(candidate)
        if len(distinct) >= limit:
            break
    return distinct


def apply_harmonic_interpretation(
    result: AnalysisResult, fundamental_hz: float | None
) -> AnalysisResult:
    """Add optional harmonic labels while retaining all inharmonic measurements."""
    result.selected_fundamental_hz = fundamental_hz
    tolerance = result.settings.f0_harmonic_tolerance_cents
    peak_references: dict[int, float] = {}
    peaks_by_frame: dict[int, list[SpectralPeak]] = defaultdict(list)
    for peak in result.peaks:
        peaks_by_frame[peak.frame_index].append(peak)
    if fundamental_hz and fundamental_hz > 0:
        for frame_index, frame_peaks in peaks_by_frame.items():
            nearest = min(frame_peaks, key=lambda item: abs(cents_between(item.frequency_hz, fundamental_hz)))
            reference = (
                nearest
                if abs(cents_between(nearest.frequency_hz, fundamental_hz)) <= tolerance
                else max(frame_peaks, key=lambda item: item.amplitude_db)
            )
            peak_references[frame_index] = reference.amplitude_db

    track_reference: float | None = None
    if fundamental_hz and fundamental_hz > 0 and result.tracks:
        nearest_track = min(
            result.tracks,
            key=lambda item: abs(cents_between(item.average_frequency_hz, fundamental_hz)),
        )
        reference_track = (
            nearest_track
            if abs(cents_between(nearest_track.average_frequency_hz, fundamental_hz)) <= tolerance
            else max(result.tracks, key=lambda item: item.average_amplitude_db)
        )
        track_reference = reference_track.average_amplitude_db

    collections: list[Iterable] = [result.peaks, result.tracks]
    for collection in collections:
        for component in collection:
            if hasattr(component, "partial_number"):
                component.partial_number = None
            if hasattr(component, "harmonic_number"):
                component.harmonic_number = None
            component.expected_harmonic_hz = None
            component.harmonic_deviation_hz = None
            component.harmonic_deviation_cents = None
            component.relative_amplitude_db = None
            if not fundamental_hz or fundamental_hz <= 0:
                continue
            if isinstance(component, SpectralPeak):
                reference_amplitude = peak_references.get(component.frame_index)
                if reference_amplitude is not None:
                    component.relative_amplitude_db = component.amplitude_db - reference_amplitude
            else:
                if track_reference is not None:
                    component.relative_amplitude_db = (
                        component.average_amplitude_db - track_reference
                    )
            frequency = (
                component.frequency_hz
                if hasattr(component, "frequency_hz")
                else component.average_frequency_hz
            )
            number = max(1, round(frequency / fundamental_hz))
            expected = fundamental_hz * number
            deviation_cents = cents_between(frequency, expected)
            component.expected_harmonic_hz = expected
            component.harmonic_deviation_hz = frequency - expected
            component.harmonic_deviation_cents = deviation_cents
            if abs(deviation_cents) <= tolerance:
                if hasattr(component, "partial_number"):
                    component.partial_number = number
                if hasattr(component, "harmonic_number"):
                    component.harmonic_number = number
    return result


def analyze_spectral(
    audio: AudioData,
    settings: AnalysisSettings | None = None,
    tuning: TuningSettings | None = None,
    start_time: float = 0.0,
    end_time: float | None = None,
) -> AnalysisResult:
    settings = replace(settings) if settings else AnalysisSettings()
    settings.mode = AnalysisMode.SPECTRAL
    tuning = replace(tuning) if tuning else TuningSettings()
    end_time = audio.duration if end_time is None else min(audio.duration, end_time)
    spectrogram = compute_spectrogram(audio.mono, audio.sample_rate, settings, start_time, end_time)
    peaks = detect_all_peaks(spectrogram, settings, tuning)
    tracks = track_partials(peaks, settings, settings.hop_size / audio.sample_rate)
    for track in tracks:
        track.pitch = describe_frequency(track.average_frequency_hz, tuning)
    representatives = _representative_peaks(tracks)
    for peak in representatives:
        peak.pitch = describe_frequency(peak.frequency_hz, tuning)
    candidates = estimate_fundamentals(representatives or peaks, settings)
    result = AnalysisResult(
        settings=settings,
        tuning=tuning,
        region_start=start_time,
        region_end=end_time,
        spectrogram=spectrogram,
        peaks=peaks,
        tracks=tracks,
        fundamental_candidates=candidates,
        analysis_notes=[
            "Peaks are direct spectral measurements; F0 and harmonic numbers are interpretations.",
            "Short or unstable peaks are retained unless suppression is explicitly enabled.",
        ],
    )
    if candidates:
        apply_harmonic_interpretation(result, candidates[0].frequency_hz)
    return result


def _yin_frame(
    frame: NDArray[np.floating], sample_rate: int, min_frequency: float, max_frequency: float
) -> tuple[float | None, float]:
    frame = np.asarray(frame, dtype=np.float64)
    frame = frame - np.mean(frame)
    count = len(frame)
    min_tau = max(2, int(sample_rate / max_frequency))
    max_tau = min(count - 2, int(sample_rate / min_frequency))
    if max_tau <= min_tau:
        return None, 0.0
    fft_size = 1 << (2 * count - 1).bit_length()
    spectrum = np.fft.rfft(frame, fft_size)
    autocorrelation = np.fft.irfft(spectrum * np.conj(spectrum), fft_size)[:count]
    prefix = np.concatenate(([0.0], np.cumsum(frame * frame)))
    taus = np.arange(1, max_tau + 1)
    difference = (
        prefix[count - taus]
        + (prefix[count] - prefix[taus])
        - 2.0 * autocorrelation[taus]
    )
    cmndf = np.ones(max_tau + 1, dtype=float)
    cumulative = np.cumsum(difference)
    cmndf[1:] = difference * taus / np.maximum(cumulative, EPSILON)
    search = cmndf[min_tau : max_tau + 1]
    below = np.flatnonzero(search < 0.15)
    if len(below):
        tau = min_tau + int(below[0])
        while tau + 1 <= max_tau and cmndf[tau + 1] < cmndf[tau]:
            tau += 1
    else:
        tau = min_tau + int(np.argmin(search))
        if cmndf[tau] > 0.45:
            return None, max(0.0, 1.0 - float(cmndf[tau]))
    refined_tau, _ = _quadratic_peak(-cmndf, tau)
    frequency = sample_rate / max(refined_tau, EPSILON)
    confidence = float(np.clip(1.0 - cmndf[tau], 0.0, 1.0))
    return float(frequency), confidence


def segment_monophonic_notes(
    contour: Sequence[MonophonicPoint],
    settings: AnalysisSettings,
    tuning: TuningSettings,
) -> list[NoteEvent]:
    voiced = [point for point in contour if point.voiced and point.frequency_hz]
    if not voiced:
        return []
    if len(contour) > 1:
        hop_seconds = float(np.median(np.diff([point.time_s for point in contour])))
    else:
        hop_seconds = settings.monophonic_min_note_duration
    groups: list[list[MonophonicPoint]] = []
    current: list[MonophonicPoint] = []
    last_time: float | None = None
    for point in contour:
        if not point.voiced or not point.frequency_hz:
            if current:
                groups.append(current)
                current = []
            last_time = point.time_s
            continue
        if (
            last_time is not None
            and point.time_s - last_time > hop_seconds * 1.8
            and current
        ):
            groups.append(current)
            current = []
        if current:
            current_midis = [frequency_to_midi(item.frequency_hz) for item in current[-7:]]
            baseline = float(np.median(current_midis))
            candidate = frequency_to_midi(point.frequency_hz)
            current_duration = current[-1].time_s - current[0].time_s + hop_seconds
            split_threshold = 0.78 if settings.monophonic_preserve_vibrato else 0.35
            if (
                abs(candidate - baseline) > split_threshold
                and current_duration >= settings.monophonic_min_note_duration
            ):
                groups.append(current)
                current = []
        current.append(point)
        last_time = point.time_s
    if current:
        groups.append(current)

    events: list[NoteEvent] = []
    for group in groups:
        duration = group[-1].time_s - group[0].time_s + hop_seconds
        if duration < settings.monophonic_min_note_duration:
            continue
        logs = [math.log(item.frequency_hz) for item in group if item.frequency_hz]
        average = math.exp(float(np.mean(logs)))
        transformed = average
        if settings.monophonic_quantize:
            transformed = quantize_frequency(
                average,
                tuning.divisions or 12,
                tuning.reference_frequency,
            )
        event = NoteEvent(
            start_time=max(0.0, group[0].time_s - hop_seconds / 2.0),
            end_time=group[-1].time_s + hop_seconds / 2.0,
            average_frequency_hz=transformed,
            confidence=float(np.mean([item.confidence for item in group])),
            measured_average_frequency_hz=average,
            amplitude_db=float(np.mean([item.amplitude_db for item in group])),
        )
        event.pitch = describe_frequency(transformed, tuning)
        events.append(event)
    return events


def analyze_monophonic(
    audio: AudioData,
    settings: AnalysisSettings | None = None,
    tuning: TuningSettings | None = None,
    start_time: float = 0.0,
    end_time: float | None = None,
) -> AnalysisResult:
    settings = replace(settings) if settings else AnalysisSettings()
    settings.mode = AnalysisMode.MONOPHONIC
    tuning = replace(tuning) if tuning else TuningSettings()
    end_time = audio.duration if end_time is None else min(end_time, audio.duration)
    start_sample = max(0, round(start_time * audio.sample_rate))
    end_sample = min(audio.frames, round(end_time * audio.sample_rate))
    frames = _frame_signal(audio.mono[start_sample:end_sample], settings.window_size, settings.hop_size)
    window = get_window("hann", settings.window_size, fftbins=True)
    contour: list[MonophonicPoint] = []
    for index, raw_frame in enumerate(frames):
        rms = math.sqrt(float(np.mean(raw_frame * raw_frame)) + EPSILON)
        amplitude_db = 20.0 * math.log10(max(rms, EPSILON))
        time_s = (start_sample + index * settings.hop_size + settings.window_size / 2) / audio.sample_rate
        if amplitude_db < settings.monophonic_silence_db:
            contour.append(MonophonicPoint(time_s, None, 0.0, amplitude_db, False))
            continue
        frequency, confidence = _yin_frame(
            raw_frame * window,
            audio.sample_rate,
            settings.monophonic_min_frequency,
            settings.monophonic_max_frequency,
        )
        voiced = bool(frequency and confidence >= 0.55)
        point = MonophonicPoint(
            time_s=time_s,
            frequency_hz=frequency if voiced else None,
            confidence=confidence,
            amplitude_db=amplitude_db,
            voiced=voiced,
            raw_frequency_hz=frequency if voiced else None,
        )
        if point.frequency_hz:
            point.pitch = describe_frequency(point.frequency_hz, tuning)
        contour.append(point)

    if settings.smoothing > 0:
        run_start = 0
        while run_start < len(contour):
            while run_start < len(contour) and not contour[run_start].voiced:
                run_start += 1
            run_end = run_start
            while run_end < len(contour) and contour[run_end].voiced:
                run_end += 1
            if run_end - run_start > 2:
                frequencies = np.asarray(
                    [point.frequency_hz for point in contour[run_start:run_end]],
                    dtype=float,
                )
                sigma = min(4.0, max(0.2, float(settings.smoothing) * 3.0))
                smoothed = np.exp(gaussian_filter1d(np.log(frequencies), sigma=sigma, mode="nearest"))
                for point, frequency in zip(contour[run_start:run_end], smoothed, strict=True):
                    point.frequency_hz = float(frequency)
                    point.pitch = describe_frequency(point.frequency_hz, tuning)
            run_start = max(run_end, run_start + 1)

    events = segment_monophonic_notes(contour, settings, tuning)
    spectrogram = compute_spectrogram(audio.mono, audio.sample_rate, settings, start_time, end_time)
    return AnalysisResult(
        settings=settings,
        tuning=tuning,
        region_start=start_time,
        region_end=end_time,
        spectrogram=spectrogram,
        monophonic_contour=contour,
        note_events=events,
        analysis_notes=[
            "The continuous YIN contour is primary; note events are a derived, editable segmentation.",
            "This mode assumes one dominant melodic source and is not used for spectral partial truth.",
        ],
    )


def estimate_polyphonic_notes(
    peaks: Sequence[SpectralPeak],
    settings: AnalysisSettings,
    tuning: TuningSettings | None = None,
) -> list[InferredNote]:
    tuning = tuning or TuningSettings()
    usable = sorted(peaks, key=lambda peak: peak.amplitude_db, reverse=True)[:40]
    if not usable:
        return []
    peak_frequencies = np.asarray([peak.frequency_hz for peak in usable], dtype=float)
    strongest_db = usable[0].amplitude_db
    residual = np.asarray(
        [10.0 ** ((peak.amplitude_db - strongest_db) / 20.0) for peak in usable], dtype=float
    )
    candidate_values: list[float] = []
    for peak in usable:
        for harmonic in range(1, min(10, settings.f0_max_harmonic) + 1):
            value = peak.frequency_hz / harmonic
            if settings.f0_min_frequency <= value <= settings.f0_max_frequency:
                candidate_values.append(value)
    candidate_values.sort()
    candidates: list[float] = []
    for value in candidate_values:
        if not candidates or abs(cents_between(value, candidates[-1])) > 22.0:
            candidates.append(value)
        else:
            candidates[-1] = math.sqrt(candidates[-1] * value)

    selected: list[InferredNote] = []
    for _ in range(settings.polyphonic_max_notes):
        best: tuple[float, float, list[int], int] | None = None
        for candidate in candidates:
            if any(abs(cents_between(candidate, note.frequency_hz)) < 55 for note in selected):
                continue
            score = 0.0
            matched: list[int] = []
            for harmonic in range(1, 11):
                expected = candidate * harmonic
                distances = np.abs(1_200.0 * np.log2(np.maximum(peak_frequencies, EPSILON) / expected))
                index = int(np.argmin(distances))
                if distances[index] <= settings.f0_harmonic_tolerance_cents:
                    closeness = 1.0 - distances[index] / settings.f0_harmonic_tolerance_cents
                    score += residual[index] * closeness / math.sqrt(harmonic)
                    matched.append(index)
            distinct_matched = sorted(set(matched))
            if not distinct_matched:
                continue
            if len(distinct_matched) == 1:
                direct_distance = abs(cents_between(peak_frequencies[distinct_matched[0]], candidate))
                if direct_distance > settings.f0_harmonic_tolerance_cents:
                    score *= 0.35
            candidate_tuple = (float(score), candidate, distinct_matched, len(distinct_matched))
            if best is None or candidate_tuple[0] > best[0]:
                best = candidate_tuple
        if best is None or best[0] < 0.08:
            break
        score, frequency, matched_indices, support = best
        confidence = float(np.clip(score / (score + 0.8), 0.0, 0.95))
        matched_peaks = [usable[index] for index in matched_indices]
        amplitude = max(peak.amplitude_db for peak in matched_peaks)
        note = InferredNote(
            frequency_hz=float(frequency),
            amplitude_db=float(amplitude),
            confidence=confidence,
            supporting_harmonics=support,
            source_peak_ids=[peak.id for peak in matched_peaks],
        )
        note.pitch = describe_frequency(note.frequency_hz, tuning)
        selected.append(note)
        residual[matched_indices] *= 0.28
    selected.sort(key=lambda note: note.frequency_hz)
    return selected


def analyze_polyphonic(
    audio: AudioData,
    settings: AnalysisSettings | None = None,
    tuning: TuningSettings | None = None,
    start_time: float = 0.0,
    end_time: float | None = None,
) -> AnalysisResult:
    settings = replace(settings) if settings else AnalysisSettings()
    settings.mode = AnalysisMode.POLYPHONIC
    tuning = replace(tuning) if tuning else TuningSettings()
    end_time = audio.duration if end_time is None else min(end_time, audio.duration)
    spectrogram = compute_spectrogram(audio.mono, audio.sample_rate, settings, start_time, end_time)
    peaks = detect_average_peaks(spectrogram, start_time, end_time, settings, tuning)
    inferred = estimate_polyphonic_notes(peaks, settings, tuning)
    candidates = estimate_fundamentals(peaks, settings)
    return AnalysisResult(
        settings=settings,
        tuning=tuning,
        region_start=start_time,
        region_end=end_time,
        spectrogram=spectrogram,
        peaks=peaks,
        fundamental_candidates=candidates,
        inferred_notes=inferred,
        analysis_notes=[
            "Experimental: notes are harmonic-sieve hypotheses, not directly measured components.",
            "Measured spectral peaks remain available independently for correction and comparison.",
        ],
    )


def analyze_audio(
    audio: AudioData,
    settings: AnalysisSettings | None = None,
    tuning: TuningSettings | None = None,
    start_time: float = 0.0,
    end_time: float | None = None,
) -> AnalysisResult:
    settings = settings or AnalysisSettings()
    if settings.mode == AnalysisMode.MONOPHONIC:
        return analyze_monophonic(audio, settings, tuning, start_time, end_time)
    if settings.mode == AnalysisMode.POLYPHONIC:
        return analyze_polyphonic(audio, settings, tuning, start_time, end_time)
    return analyze_spectral(audio, settings, tuning, start_time, end_time)
