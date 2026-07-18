from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.floating]


def make_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:12]}"


class AnalysisMode(StrEnum):
    SPECTRAL = "spectral-partials"
    MONOPHONIC = "monophonic-pitch"
    POLYPHONIC = "experimental-polyphonic"


class EvidenceKind(StrEnum):
    MEASURED_PEAK = "measured-peak"
    TRACKED_PARTIAL = "tracked-partial"
    INFERRED_FUNDAMENTAL = "inferred-fundamental"
    INFERRED_NOTE = "inferred-note"


class PitchDisplay(StrEnum):
    TWELVE_TET = "12-tet"
    QUARTER_TONE = "quarter-tone"
    EIGHTH_TONE = "eighth-tone"
    CUSTOM_EDO = "custom-edo"
    EXACT = "exact-frequency"


class PitchSpelling(StrEnum):
    SHARPS = "sharps"
    FLATS = "flats"
    NUMERIC = "numeric"


@dataclass(slots=True)
class TuningSettings:
    reference_frequency: float = 440.0
    display: PitchDisplay = PitchDisplay.TWELVE_TET
    custom_edo: int = 12
    spelling: PitchSpelling = PitchSpelling.SHARPS

    @property
    def divisions(self) -> int | None:
        return {
            PitchDisplay.TWELVE_TET: 12,
            PitchDisplay.QUARTER_TONE: 24,
            PitchDisplay.EIGHTH_TONE: 48,
            PitchDisplay.CUSTOM_EDO: self.custom_edo,
            PitchDisplay.EXACT: None,
        }[self.display]


@dataclass(slots=True)
class AnalysisSettings:
    mode: AnalysisMode = AnalysisMode.SPECTRAL
    min_frequency: float = 30.0
    max_frequency: float = 12_000.0
    amplitude_threshold_db: float = -80.0
    max_partials: int = 64
    minimum_partial_duration: float = 0.10
    window_size: int = 8192
    hop_size: int = 1024
    smoothing: float = 0.15
    noise_percentile: float = 20.0
    noise_margin_db: float = 12.0
    peak_prominence_db: float = 6.0
    include_transients: bool = True
    suppress_unstable: bool = False
    track_frequency_tolerance_cents: float = 80.0
    track_amplitude_tolerance_db: float = 18.0
    track_max_gap_frames: int = 3
    f0_min_frequency: float = 40.0
    f0_max_frequency: float = 2_000.0
    f0_max_harmonic: int = 16
    f0_harmonic_tolerance_cents: float = 45.0
    monophonic_min_frequency: float = 50.0
    monophonic_max_frequency: float = 2_000.0
    monophonic_silence_db: float = -60.0
    monophonic_min_note_duration: float = 0.08
    monophonic_preserve_vibrato: bool = True
    monophonic_quantize: bool = False
    polyphonic_max_notes: int = 6

    def validate(self, sample_rate: int | None = None) -> None:
        if self.window_size < 128 or self.window_size & (self.window_size - 1):
            raise ValueError("Analysis window must be a power of two of at least 128 samples")
        if not 1 <= self.hop_size <= self.window_size:
            raise ValueError("Hop size must be between 1 and the analysis window")
        if sample_rate and self.max_frequency > sample_rate / 2:
            self.max_frequency = sample_rate / 2
        if self.min_frequency < 0 or self.max_frequency <= self.min_frequency:
            raise ValueError("Frequency range is invalid after applying the audio Nyquist limit")
        if not 1 <= self.max_partials <= 2048:
            raise ValueError("Maximum partial count must be between 1 and 2048")
        if not 0 <= self.noise_percentile <= 100:
            raise ValueError("Noise percentile must be between 0 and 100")


@dataclass(slots=True)
class AudioData:
    samples: FloatArray
    sample_rate: int
    source_path: Path | None = None
    display_name: str = "Untitled recording"
    recorded: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        data = np.asarray(self.samples, dtype=np.float32)
        if data.ndim == 1:
            data = data[:, None]
        if data.ndim != 2 or data.shape[0] == 0:
            raise ValueError("Audio samples must contain at least one frame")
        if self.sample_rate <= 0:
            raise ValueError("Sample rate must be positive")
        self.samples = np.ascontiguousarray(np.clip(data, -1.0, 1.0))

    @property
    def channels(self) -> int:
        return int(self.samples.shape[1])

    @property
    def frames(self) -> int:
        return int(self.samples.shape[0])

    @property
    def duration(self) -> float:
        return self.frames / self.sample_rate

    @property
    def mono(self) -> NDArray[np.float32]:
        if self.channels == 1:
            return np.asarray(self.samples[:, 0], dtype=np.float32)
        return np.asarray(np.mean(self.samples, axis=1), dtype=np.float32)


@dataclass(slots=True)
class PitchLabel:
    measured_frequency_hz: float
    nearest_midi: float
    quantized_midi: float
    note_name: str
    octave: int
    cents_from_12tet: float
    quantization_cents: float
    display: str


@dataclass(slots=True)
class SpectralPeak:
    frame_index: int
    time_s: float
    frequency_hz: float
    amplitude_db: float
    confidence: float
    id: str = field(default_factory=lambda: make_id("peak"))
    kind: EvidenceKind = EvidenceKind.MEASURED_PEAK
    stability: float = 0.0
    duration_s: float = 0.0
    track_id: str | None = None
    partial_number: int | None = None
    expected_harmonic_hz: float | None = None
    harmonic_deviation_hz: float | None = None
    harmonic_deviation_cents: float | None = None
    relative_amplitude_db: float | None = None
    pitch: PitchLabel | None = None
    visible: bool = True
    muted: bool = False
    marked_for_export: bool = True
    label_override: str | None = None


@dataclass(slots=True)
class PartialPoint:
    frame_index: int
    time_s: float
    frequency_hz: float
    amplitude_db: float
    confidence: float
    peak_id: str | None = None


@dataclass(slots=True)
class PartialTrack:
    points: list[PartialPoint]
    id: str = field(default_factory=lambda: make_id("track"))
    kind: EvidenceKind = EvidenceKind.TRACKED_PARTIAL
    average_frequency_hz: float = 0.0
    average_amplitude_db: float = -120.0
    duration_s: float = 0.0
    frequency_stability: float = 0.0
    confidence: float = 0.0
    harmonic_number: int | None = None
    expected_harmonic_hz: float | None = None
    harmonic_deviation_hz: float | None = None
    harmonic_deviation_cents: float | None = None
    relative_amplitude_db: float | None = None
    pitch: PitchLabel | None = None
    visible: bool = True
    muted: bool = False
    marked_for_export: bool = True
    label_override: str | None = None
    user_edited: bool = False

    @property
    def start_time(self) -> float:
        return self.points[0].time_s if self.points else 0.0

    @property
    def end_time(self) -> float:
        return self.points[-1].time_s if self.points else 0.0


@dataclass(slots=True)
class FundamentalCandidate:
    frequency_hz: float
    confidence: float
    supporting_harmonics: int
    score: float
    kind: EvidenceKind = EvidenceKind.INFERRED_FUNDAMENTAL


@dataclass(slots=True)
class MonophonicPoint:
    time_s: float
    frequency_hz: float | None
    confidence: float
    amplitude_db: float
    voiced: bool
    pitch: PitchLabel | None = None
    raw_frequency_hz: float | None = None


@dataclass(slots=True)
class NoteEvent:
    start_time: float
    end_time: float
    average_frequency_hz: float
    confidence: float
    pitch: PitchLabel | None = None
    measured_average_frequency_hz: float | None = None
    amplitude_db: float = -12.0
    id: str = field(default_factory=lambda: make_id("note"))
    kind: EvidenceKind = EvidenceKind.INFERRED_NOTE
    visible: bool = True
    muted: bool = False
    marked_for_export: bool = True
    label_override: str | None = None
    user_edited: bool = False


@dataclass(slots=True)
class InferredNote:
    frequency_hz: float
    amplitude_db: float
    confidence: float
    supporting_harmonics: int
    source_peak_ids: list[str] = field(default_factory=list)
    pitch: PitchLabel | None = None
    id: str = field(default_factory=lambda: make_id("hypothesis"))
    kind: EvidenceKind = EvidenceKind.INFERRED_NOTE
    visible: bool = True
    muted: bool = False
    marked_for_export: bool = True
    label_override: str | None = None
    user_edited: bool = False


@dataclass(slots=True)
class SpectrogramData:
    times: FloatArray
    frequencies: FloatArray
    magnitude_db: FloatArray
    window_size: int
    hop_size: int


@dataclass(slots=True)
class AnalysisResult:
    settings: AnalysisSettings
    tuning: TuningSettings
    region_start: float
    region_end: float
    spectrogram: SpectrogramData | None = None
    peaks: list[SpectralPeak] = field(default_factory=list)
    tracks: list[PartialTrack] = field(default_factory=list)
    fundamental_candidates: list[FundamentalCandidate] = field(default_factory=list)
    selected_fundamental_hz: float | None = None
    monophonic_contour: list[MonophonicPoint] = field(default_factory=list)
    note_events: list[NoteEvent] = field(default_factory=list)
    inferred_notes: list[InferredNote] = field(default_factory=list)
    analysis_notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ReductionSettings:
    rank_by: str = "strongest"
    min_frequency: float = 20.0
    max_frequency: float = 20_000.0
    amplitude_threshold_db: float = -90.0
    minimum_stability: float = 0.0
    maximum_pitches: int = 12
    duplicate_tolerance_cents: float = 20.0
    transpose_cents: float = 0.0
    compress_to_range: bool = False
    target_min_frequency: float = 130.81
    target_max_frequency: float = 1_046.50
    quantize_divisions: int | None = None


@dataclass(slots=True)
class ReducedPitch:
    source_ids: list[str]
    original_frequency_hz: float
    transformed_frequency_hz: float
    amplitude_db: float
    stability: float
    operations: list[str] = field(default_factory=list)
    pitch: PitchLabel | None = None
    id: str = field(default_factory=lambda: make_id("reduced"))
