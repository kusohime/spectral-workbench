"""Generate reopenable example projects from the deterministic fixtures."""

from __future__ import annotations

from pathlib import Path

from spectral_workbench.audio import import_audio
from spectral_workbench.dsp import analyze_audio
from spectral_workbench.models import (
    AnalysisMode,
    AnalysisSettings,
    PitchDisplay,
    ReductionSettings,
    TuningSettings,
)
from spectral_workbench.project import ProjectData, save_project
from spectral_workbench.reduction import reduce_spectrum

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
EXAMPLES = ROOT / "examples"


def build(
    source_name: str,
    project_name: str,
    mode: AnalysisMode,
    *,
    reduce_to: int | None = None,
    tuning: TuningSettings | None = None,
) -> tuple[Path, str]:
    audio = import_audio(FIXTURES / source_name)
    settings = AnalysisSettings(
        mode=mode,
        window_size=4_096,
        hop_size=512,
        min_frequency=30,
        max_frequency=8_000,
        smoothing=0.05,
    )
    tuning = tuning or TuningSettings()
    result = analyze_audio(audio, settings, tuning, 0.0, audio.duration)
    reduction_settings = ReductionSettings()
    reduced = []
    if reduce_to:
        reduction_settings = ReductionSettings(
            rank_by="strongest",
            min_frequency=80,
            max_frequency=4_000,
            amplitude_threshold_db=-65,
            minimum_stability=0.15,
            maximum_pitches=reduce_to,
            duplicate_tolerance_cents=18,
            quantize_divisions=24,
        )
        reduced = reduce_spectrum(result.tracks or result.peaks, reduction_settings, tuning)
    state = ProjectData(
        audio=audio,
        settings=settings,
        tuning=tuning,
        result=result,
        selected_ranges=[(0.0, audio.duration)],
        reduction_settings=reduction_settings,
        reductions=reduced,
        metadata={
            "example": True,
            "description": {
                AnalysisMode.SPECTRAL: "Inharmonic bell modes, partial tracks, F0 candidates, and a quarter-tone reduction.",
                AnalysisMode.MONOPHONIC: "Continuous 440 Hz vibrato contour and conservative note segmentation.",
                AnalysisMode.POLYPHONIC: "Measured C-major spectrum plus explicitly experimental note hypotheses.",
            }[mode],
        },
    )
    output = save_project(EXAMPLES / project_name, state, embed_audio=False)
    return output, state.metadata["description"]


def main() -> int:
    EXAMPLES.mkdir(parents=True, exist_ok=True)
    examples = [
        build(
            "bell_like.wav",
            "bell_partial_analysis.swork",
            AnalysisMode.SPECTRAL,
            reduce_to=12,
            tuning=TuningSettings(display=PitchDisplay.QUARTER_TONE),
        ),
        build("vibrato.wav", "vibrato_monophonic.swork", AnalysisMode.MONOPHONIC),
        build("c_major_chord.wav", "c_major_experimental.swork", AnalysisMode.POLYPHONIC),
    ]
    lines = [
        "# Example projects",
        "",
        "Open these `.swork` files from Spectral Workbench. Their source audio is referenced "
        "relatively from `../tests/fixtures`; keep the repository layout together or use the "
        "relink prompt.",
        "",
        "| Project | Purpose |",
        "|---|---|",
    ]
    lines.extend(f"| `{path.name}` | {description} |" for path, description in examples)
    (EXAMPLES / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated {len(examples)} projects in {EXAMPLES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

