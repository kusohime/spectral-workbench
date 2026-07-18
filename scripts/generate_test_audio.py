"""Generate deterministic audio fixtures used by tests, examples, and documentation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "tests" / "fixtures"
SAMPLE_RATE = 48_000
RNG = np.random.default_rng(20260717)


def fade(samples: np.ndarray, seconds: float = 0.012) -> np.ndarray:
    result = np.asarray(samples, dtype=float).copy()
    count = min(round(seconds * SAMPLE_RATE), len(result) // 2)
    if count:
        ramp = np.sin(np.linspace(0, np.pi / 2, count)) ** 2
        result[:count] *= ramp
        result[-count:] *= ramp[::-1]
    return result


def oscillator(frequency: float | np.ndarray, duration: float, amplitude: float = 0.5) -> np.ndarray:
    count = round(duration * SAMPLE_RATE)
    if np.isscalar(frequency):
        phase = 2 * np.pi * float(frequency) * np.arange(count) / SAMPLE_RATE
    else:
        values = np.asarray(frequency, dtype=float)[:count]
        phase = 2 * np.pi * np.cumsum(values) / SAMPLE_RATE
    return amplitude * np.sin(phase)


def normalize(samples: np.ndarray, peak_db: float = -6.0) -> np.ndarray:
    peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
    target = 10 ** (peak_db / 20)
    return samples if peak <= target or peak == 0 else samples * target / peak


def save(name: str, samples: np.ndarray, description: str, manifest: list[tuple[str, str]]) -> None:
    path = OUTPUT / f"{name}.wav"
    sf.write(path, normalize(samples).astype(np.float32), SAMPLE_RATE, subtype="PCM_24")
    manifest.append((path.name, description))


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest: list[tuple[str, str]] = []

    save("sine_440", fade(oscillator(440, 1.5)), "440 Hz sine, -6 dBFS peak", manifest)

    notes = []
    for midi in range(60, 72):
        frequency = 440 * 2 ** ((midi - 69) / 12)
        notes.append(fade(oscillator(frequency, 0.22), 0.008))
        notes.append(np.zeros(round(0.025 * SAMPLE_RATE)))
    save("chromatic_sine_scale", np.concatenate(notes), "C4–B4 chromatic sine scale", manifest)

    duration = 2.0
    harmonic = sum(
        oscillator(110 * number, duration, 0.72 / number) for number in range(1, 13)
    )
    save("harmonic_series_110", fade(harmonic), "110 Hz fundamental, harmonics 1–12", manifest)

    inharmonic_frequencies = [137.0, 233.0, 359.0, 487.0, 701.0]
    inharmonic = sum(
        oscillator(value, 1.8, 0.48 / np.sqrt(index + 1))
        for index, value in enumerate(inharmonic_frequencies)
    )
    save(
        "inharmonic_collection",
        fade(inharmonic),
        "Inharmonic modes: 137, 233, 359, 487, 701 Hz",
        manifest,
    )

    dyad = oscillator(440, 1.5, 0.42) + oscillator(660, 1.5, 0.32)
    save("two_simultaneous_tones", fade(dyad), "440 and 660 Hz simultaneous tones", manifest)

    chord_frequencies = [261.625565, 329.627557, 391.995436]
    chord = np.zeros(round(1.8 * SAMPLE_RATE))
    for root in chord_frequencies:
        for harmonic_number in range(1, 7):
            chord += oscillator(root * harmonic_number, 1.8, 0.28 / harmonic_number)
    save("c_major_chord", fade(chord), "C4–E4–G4 complex-tone chord", manifest)

    time = np.arange(round(2.0 * SAMPLE_RATE)) / SAMPLE_RATE
    vibrato_hz = 196 * 2 ** ((18 * np.sin(2 * np.pi * 4.7 * time)) / 1200)
    bowed = np.zeros_like(time)
    phase_base = 2 * np.pi * np.cumsum(vibrato_hz) / SAMPLE_RATE
    for number in range(1, 14):
        bowed += (0.35 / number**0.8) * np.sin(number * phase_base + 0.17 * number)
    noise = sosfilt(butter(3, [250, 7_000], btype="bandpass", fs=SAMPLE_RATE, output="sos"), RNG.normal(0, 1, len(time)))
    bowed += 0.028 * noise * (0.65 + 0.35 * np.sin(2 * np.pi * 1.3 * time))
    save("noisy_instrumental", fade(bowed, 0.04), "Synthetic bowed-string-like tone with band noise", manifest)

    bell_modes = [440.0, 592.9, 818.4, 1_165.1, 1_581.4]
    time = np.arange(round(3.0 * SAMPLE_RATE)) / SAMPLE_RATE
    bell = np.zeros_like(time)
    for index, frequency in enumerate(bell_modes):
        decay = np.exp(-time / (1.5 - 0.19 * index))
        bell += (0.54 / (index + 1) ** 0.45) * decay * np.sin(2 * np.pi * frequency * time)
    bell += 0.08 * np.exp(-time / 0.025) * RNG.normal(0, 1, len(time))
    save("bell_like", fade(bell, 0.003), "Inharmonic decaying bell modes plus attack noise", manifest)

    time = np.arange(round(2.5 * SAMPLE_RATE)) / SAMPLE_RATE
    gliss_frequency = 220 * 2 ** (2 * time / time[-1])
    save("glissando", fade(oscillator(gliss_frequency, 2.5)), "Exponential 220–880 Hz glissando", manifest)

    time = np.arange(round(2.0 * SAMPLE_RATE)) / SAMPLE_RATE
    vibrato_frequency = 440 * 2 ** ((50 * np.sin(2 * np.pi * 5 * time)) / 1200)
    save("vibrato", fade(oscillator(vibrato_frequency, 2.0)), "440 Hz with ±50 cent, 5 Hz vibrato", manifest)

    transient = np.zeros(round(1.0 * SAMPLE_RATE))
    start = round(0.45 * SAMPLE_RATE)
    length = round(0.008 * SAMPLE_RATE)
    transient[start : start + length] = RNG.normal(0, 0.75, length) * np.hanning(length)
    save("short_transient", transient, "8 ms noise transient at 450 ms", manifest)

    save("silence", np.zeros(SAMPLE_RATE), "Digital silence", manifest)
    low_noise = RNG.normal(0, 10 ** (-72 / 20), SAMPLE_RATE)
    save("low_background_noise", low_noise, "White background noise near -72 dBFS", manifest)

    readme = [
        "# Generated test audio",
        "",
        "Deterministic fixtures generated by `scripts/generate_test_audio.py` at 48 kHz/24-bit PCM.",
        "They are synthetic and may be regenerated at any time. The final OGG fixture is a",
        "separately sourced CC0 real piano recording and is not overwritten by this script.",
        "",
        "| File | Ground truth / purpose |",
        "|---|---|",
    ]
    readme.extend(f"| `{name}` | {description} |" for name, description in manifest)
    readme.append(
        "| `recorded_piano_c_d_e.ogg` | Real piano playing C–D–E; CC0 recording by "
        "LuisCG11 / Busca tu equilibrio… (Namaste), via Wikimedia Commons |"
    )
    (OUTPUT / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    print(f"Generated {len(manifest)} fixtures in {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
