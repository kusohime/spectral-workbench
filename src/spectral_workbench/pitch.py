from __future__ import annotations

import math

from .models import PitchDisplay, PitchLabel, PitchSpelling, TuningSettings

SHARP_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
FLAT_NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")


def frequency_to_midi(frequency_hz: float, reference_frequency: float = 440.0) -> float:
    if frequency_hz <= 0 or reference_frequency <= 0:
        raise ValueError("Frequencies must be positive")
    return 69.0 + 12.0 * math.log2(frequency_hz / reference_frequency)


def midi_to_frequency(midi: float, reference_frequency: float = 440.0) -> float:
    if reference_frequency <= 0:
        raise ValueError("Reference frequency must be positive")
    return reference_frequency * 2.0 ** ((midi - 69.0) / 12.0)


def cents_between(frequency_hz: float, reference_hz: float) -> float:
    if frequency_hz <= 0 or reference_hz <= 0:
        raise ValueError("Frequencies must be positive")
    return 1_200.0 * math.log2(frequency_hz / reference_hz)


def _twelve_tet_name(midi_note: int, spelling: PitchSpelling) -> tuple[str, int]:
    names = FLAT_NAMES if spelling == PitchSpelling.FLATS else SHARP_NAMES
    return names[midi_note % 12], midi_note // 12 - 1


def describe_frequency(
    frequency_hz: float, tuning: TuningSettings | None = None
) -> PitchLabel:
    tuning = tuning or TuningSettings()
    exact_midi = frequency_to_midi(frequency_hz, tuning.reference_frequency)
    nearest_midi = round(exact_midi)
    nearest_hz = midi_to_frequency(nearest_midi, tuning.reference_frequency)
    cents_12 = cents_between(frequency_hz, nearest_hz)
    divisions = tuning.divisions

    if divisions is None:
        quantized_midi = exact_midi
        quantization_cents = 0.0
    else:
        edo_step = round((exact_midi - 69.0) * divisions / 12.0)
        quantized_midi = 69.0 + edo_step * 12.0 / divisions
        quantized_hz = midi_to_frequency(quantized_midi, tuning.reference_frequency)
        quantization_cents = cents_between(frequency_hz, quantized_hz)

    base_note = round(quantized_midi)
    name, octave = _twelve_tet_name(base_note, tuning.spelling)
    offset_from_base = (quantized_midi - base_note) * 100.0

    if tuning.spelling == PitchSpelling.NUMERIC or (
        divisions not in (None, 12, 24, 48) and tuning.display == PitchDisplay.CUSTOM_EDO
    ):
        if divisions is None:
            display = f"{frequency_hz:.3f} Hz"
        else:
            step = round((exact_midi - 69.0) * divisions / 12.0)
            display = f"EDO{divisions}:{step:+d} from A4"
        note_name = display
    else:
        accidental = ""
        if abs(offset_from_base) >= 12.5:
            accidental = f" {offset_from_base:+.0f}c"
        note_name = name
        display = f"{name}{octave}{accidental}"

    if tuning.display == PitchDisplay.EXACT:
        display = f"{frequency_hz:.3f} Hz ({name}{octave} {cents_12:+.1f}c)"

    return PitchLabel(
        measured_frequency_hz=frequency_hz,
        nearest_midi=float(nearest_midi),
        quantized_midi=quantized_midi,
        note_name=note_name,
        octave=octave,
        cents_from_12tet=cents_12,
        quantization_cents=quantization_cents,
        display=display,
    )


def quantize_frequency(
    frequency_hz: float, divisions: int, reference_frequency: float = 440.0
) -> float:
    if divisions < 1:
        raise ValueError("Equal divisions of the octave must be positive")
    midi = frequency_to_midi(frequency_hz, reference_frequency)
    step = round((midi - 69.0) * divisions / 12.0)
    return reference_frequency * 2.0 ** (step / divisions)

