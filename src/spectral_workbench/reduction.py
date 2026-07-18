"""Non-destructive tools for turning spectra into compositional pitch sets.

The functions in this module never modify measured peaks or partial tracks.  A
reduction produces :class:`~spectral_workbench.models.ReducedPitch` objects
whose ``original_frequency_hz`` remains tied to the measurement and whose
``operations`` describe every pitch-domain transformation.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import replace

from .models import (
    PartialTrack,
    PitchDisplay,
    ReducedPitch,
    ReductionSettings,
    SpectralPeak,
    TuningSettings,
)
from .pitch import cents_between, describe_frequency, quantize_frequency

SourcePitch = SpectralPeak | PartialTrack | ReducedPitch


def transpose_frequency(frequency_hz: float, cents: float) -> float:
    """Return ``frequency_hz`` transposed by ``cents`` without quantization."""

    if not math.isfinite(frequency_hz) or frequency_hz <= 0:
        raise ValueError("Frequency must be a finite positive number")
    if not math.isfinite(cents):
        raise ValueError("Transposition must be finite")
    return frequency_hz * 2.0 ** (cents / 1_200.0)


def octave_compress_frequency(
    frequency_hz: float, minimum_hz: float, maximum_hz: float
) -> tuple[float, int]:
    """Fold a frequency by whole octaves into a target range.

    The returned integer is the applied octave displacement.  A target range
    narrower than an octave cannot contain every possible pitch class.  In
    that case the nearest octave-equivalent frequency is returned, which may
    sit just outside the range rather than silently changing pitch class.
    """

    if not all(math.isfinite(value) for value in (frequency_hz, minimum_hz, maximum_hz)):
        raise ValueError("Frequencies must be finite")
    if frequency_hz <= 0 or minimum_hz <= 0 or maximum_hz <= minimum_hz:
        raise ValueError("Target frequency range is invalid")

    low_octave = math.ceil(math.log2(minimum_hz / frequency_hz))
    high_octave = math.floor(math.log2(maximum_hz / frequency_hz))
    if low_octave <= high_octave:
        octave = min(max(0, low_octave), high_octave)
    else:
        # No octave equivalent fits.  Select the candidate closest to either
        # boundary in log-frequency space and preserve its pitch class.
        candidates = {low_octave, high_octave}
        octave = min(
            candidates,
            key=lambda shift: min(
                abs(math.log2((frequency_hz * 2.0**shift) / minimum_hz)),
                abs(math.log2((frequency_hz * 2.0**shift) / maximum_hz)),
            ),
        )
    return frequency_hz * 2.0**octave, int(octave)


def _source_values(source: SourcePitch) -> tuple[list[str], float, float, float, list[str]]:
    if isinstance(source, SpectralPeak):
        return (
            [source.id],
            float(source.frequency_hz),
            float(source.amplitude_db),
            float(source.stability),
            [],
        )
    if isinstance(source, PartialTrack):
        frequency = source.average_frequency_hz
        amplitude = source.average_amplitude_db
        if source.points:
            if frequency <= 0:
                frequency = sum(point.frequency_hz for point in source.points) / len(source.points)
            if not math.isfinite(amplitude) or amplitude <= -120.0:
                amplitude = sum(point.amplitude_db for point in source.points) / len(source.points)
        return (
            [source.id],
            float(frequency),
            float(amplitude),
            float(source.frequency_stability),
            [],
        )
    if isinstance(source, ReducedPitch):
        return (
            list(source.source_ids),
            float(source.original_frequency_hz),
            float(source.amplitude_db),
            float(source.stability),
            list(source.operations),
        )
    raise TypeError(f"Unsupported reduction source: {type(source).__name__}")


def _validate_settings(settings: ReductionSettings) -> None:
    finite_values = (
        settings.min_frequency,
        settings.max_frequency,
        settings.amplitude_threshold_db,
        settings.minimum_stability,
        settings.duplicate_tolerance_cents,
        settings.transpose_cents,
        settings.target_min_frequency,
        settings.target_max_frequency,
    )
    if not all(math.isfinite(value) for value in finite_values):
        raise ValueError("Reduction settings must be finite")
    if settings.min_frequency <= 0 or settings.max_frequency <= settings.min_frequency:
        raise ValueError("Reduction frequency range is invalid")
    if settings.maximum_pitches < 1:
        raise ValueError("Maximum pitch count must be positive")
    if settings.duplicate_tolerance_cents < 0:
        raise ValueError("Duplicate tolerance cannot be negative")
    if not 0 <= settings.minimum_stability <= 1:
        raise ValueError("Minimum stability must be between zero and one")
    if settings.compress_to_range and (
        settings.target_min_frequency <= 0
        or settings.target_max_frequency <= settings.target_min_frequency
    ):
        raise ValueError("Compression target range is invalid")
    if settings.quantize_divisions is not None and settings.quantize_divisions < 1:
        raise ValueError("Equal divisions of the octave must be positive")


def _rank_key(item: ReducedPitch, rank_by: str) -> tuple[float, ...]:
    normalized = rank_by.strip().lower().replace("_", "-")
    if normalized in {"strongest", "amplitude", "loudest", "top", "top-n"}:
        return (-item.amplitude_db, -item.stability, item.original_frequency_hz)
    if normalized in {"stable", "stability", "most-stable", "most stable"}:
        return (-item.stability, -item.amplitude_db, item.original_frequency_hz)
    if normalized in {"lowest", "frequency", "ascending", "register"}:
        return (item.original_frequency_hz, -item.amplitude_db)
    if normalized in {"highest", "descending"}:
        return (-item.original_frequency_hz, -item.amplitude_db)
    raise ValueError(f"Unknown reduction ranking: {rank_by!r}")


def _deduplicate(
    ranked: list[ReducedPitch], tolerance_cents: float
) -> list[ReducedPitch]:
    if tolerance_cents <= 0:
        return ranked

    retained: list[ReducedPitch] = []
    for candidate in ranked:
        duplicate = next(
            (
                existing
                for existing in retained
                if abs(
                    cents_between(
                        candidate.original_frequency_hz, existing.original_frequency_hz
                    )
                )
                <= tolerance_cents
            ),
            None,
        )
        if duplicate is None:
            retained.append(candidate)
            continue

        for source_id in candidate.source_ids:
            if source_id not in duplicate.source_ids:
                duplicate.source_ids.append(source_id)
        duplicate.operations.append(
            "merged near-duplicate "
            f"{candidate.original_frequency_hz:.9g} Hz within {tolerance_cents:g} cents"
        )
    return retained


def _deduplicate_transformed(
    ranked: list[ReducedPitch], tolerance_cents: float
) -> list[ReducedPitch]:
    """Remove collisions introduced by octave folding or pitch quantization."""

    if tolerance_cents <= 0:
        return ranked
    retained: list[ReducedPitch] = []
    for candidate in ranked:
        duplicate = next(
            (
                existing
                for existing in retained
                if abs(
                    cents_between(
                        candidate.transformed_frequency_hz,
                        existing.transformed_frequency_hz,
                    )
                )
                <= tolerance_cents
            ),
            None,
        )
        if duplicate is None:
            retained.append(candidate)
            continue
        duplicate.source_ids.extend(
            source_id
            for source_id in candidate.source_ids
            if source_id not in duplicate.source_ids
        )
        duplicate.operations.append(
            "merged transformed duplicate "
            f"{candidate.transformed_frequency_hz:.9g} Hz within {tolerance_cents:g} cents"
        )
    return retained


def _display_tuning(tuning: TuningSettings, divisions: int | None) -> TuningSettings:
    if divisions is None:
        return tuning
    if divisions == 12:
        display = PitchDisplay.TWELVE_TET
    elif divisions == 24:
        display = PitchDisplay.QUARTER_TONE
    elif divisions == 48:
        display = PitchDisplay.EIGHTH_TONE
    else:
        display = PitchDisplay.CUSTOM_EDO
    return replace(tuning, display=display, custom_edo=divisions)


def reduce_spectrum(
    sources: Iterable[SourcePitch],
    settings: ReductionSettings | None = None,
    tuning: TuningSettings | None = None,
) -> list[ReducedPitch]:
    """Filter, rank, de-duplicate, transform, and label measured frequencies.

    Filtering and ranking always use the exact measured/track-summary values.
    Transposition, octave folding, and EDO quantization only update
    ``transformed_frequency_hz``.  Existing ``ReducedPitch`` inputs are copied,
    allowing another non-destructive reduction pass without changing them.
    """

    settings = settings or ReductionSettings()
    tuning = tuning or TuningSettings()
    _validate_settings(settings)

    candidates: list[ReducedPitch] = []
    for source in sources:
        source_ids, frequency, amplitude, stability, prior_operations = _source_values(source)
        if not math.isfinite(frequency) or frequency <= 0:
            continue
        if not math.isfinite(amplitude):
            continue
        if not math.isfinite(stability):
            stability = 0.0
        if not settings.min_frequency <= frequency <= settings.max_frequency:
            continue
        if amplitude < settings.amplitude_threshold_db:
            continue
        if stability < settings.minimum_stability:
            continue
        candidates.append(
            ReducedPitch(
                source_ids=source_ids,
                original_frequency_hz=frequency,
                transformed_frequency_hz=frequency,
                amplitude_db=amplitude,
                stability=stability,
                operations=prior_operations,
            )
        )

    ranked = sorted(candidates, key=lambda item: _rank_key(item, settings.rank_by))
    reduced = _deduplicate(ranked, settings.duplicate_tolerance_cents)

    pitch_tuning = _display_tuning(tuning, settings.quantize_divisions)
    for item in reduced:
        transformed = item.transformed_frequency_hz
        if settings.transpose_cents:
            transformed = transpose_frequency(transformed, settings.transpose_cents)
            item.operations.append(f"transposed {settings.transpose_cents:+g} cents")

        if settings.compress_to_range:
            transformed, octaves = octave_compress_frequency(
                transformed,
                settings.target_min_frequency,
                settings.target_max_frequency,
            )
            if octaves:
                item.operations.append(
                    f"octave-compressed {octaves:+d} octave"
                    f"{'s' if abs(octaves) != 1 else ''} into "
                    f"{settings.target_min_frequency:g}-{settings.target_max_frequency:g} Hz"
                )

        if settings.quantize_divisions is not None:
            before_quantization = transformed
            transformed = quantize_frequency(
                transformed,
                settings.quantize_divisions,
                tuning.reference_frequency,
            )
            deviation = cents_between(before_quantization, transformed)
            item.operations.append(
                f"quantized to {settings.quantize_divisions}-EDO "
                f"(source deviation {deviation:+.6g} cents)"
            )

        item.transformed_frequency_hz = transformed
        item.pitch = describe_frequency(transformed, pitch_tuning)

    reduced = _deduplicate_transformed(reduced, settings.duplicate_tolerance_cents)
    return reduced[: settings.maximum_pitches]


# Descriptive aliases used by the UI/service layer and by older project files.
reduce_peaks = reduce_spectrum
reduce_partial_collection = reduce_spectrum
spectral_reduction = reduce_spectrum


__all__ = [
    "SourcePitch",
    "octave_compress_frequency",
    "reduce_partial_collection",
    "reduce_peaks",
    "reduce_spectrum",
    "spectral_reduction",
    "transpose_frequency",
]
