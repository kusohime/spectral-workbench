import math

import pytest

from spectral_workbench.models import PitchDisplay, PitchSpelling, TuningSettings
from spectral_workbench.pitch import (
    cents_between,
    describe_frequency,
    frequency_to_midi,
    midi_to_frequency,
    quantize_frequency,
)


def test_frequency_midi_round_trip() -> None:
    for frequency in (55.0, 261.625565, 440.0, 1_760.0):
        assert midi_to_frequency(frequency_to_midi(frequency)) == pytest.approx(frequency, rel=1e-12)


def test_reference_frequency_and_spelling() -> None:
    tuning = TuningSettings(reference_frequency=442.0, spelling=PitchSpelling.FLATS)
    label = describe_frequency(442.0, tuning)
    assert label.display.startswith("A4")
    assert label.cents_from_12tet == pytest.approx(0.0, abs=1e-9)
    assert describe_frequency(277.1826, tuning).note_name in {"C#", "Db"}


@pytest.mark.parametrize("divisions", [12, 24, 48, 19, 31])
def test_arbitrary_edo_quantization_is_non_destructive(divisions: int) -> None:
    frequency = 451.37
    quantized = quantize_frequency(frequency, divisions)
    assert quantized > 0
    assert abs(cents_between(frequency, quantized)) <= 600 / divisions + 1e-9
    assert frequency == 451.37


def test_exact_display_preserves_measured_frequency() -> None:
    tuning = TuningSettings(display=PitchDisplay.EXACT)
    label = describe_frequency(443.21, tuning)
    assert label.measured_frequency_hz == 443.21
    assert "443.210 Hz" in label.display
    assert math.isfinite(label.cents_from_12tet)

