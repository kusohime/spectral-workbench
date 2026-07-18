"""Headless companion for repeatable offline analysis and export."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .audio import import_audio
from .dsp import analyze_audio
from .exporters import (
    export_csv,
    export_json,
    export_midi,
    export_musicxml,
    export_pitch_list,
    export_wav,
)
from .models import (
    AnalysisMode,
    AnalysisSettings,
    PitchDisplay,
    PitchSpelling,
    ReductionSettings,
    TuningSettings,
)
from .project import ProjectData, save_project
from .reduction import reduce_spectrum
from .synthesis import synthesize_note_events, synthesize_peaks, synthesize_tracks

MODE_ALIASES = {
    "spectral": AnalysisMode.SPECTRAL,
    "monophonic": AnalysisMode.MONOPHONIC,
    "polyphonic": AnalysisMode.POLYPHONIC,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spectral-workbench-cli",
        description="Analyze audio locally and export composer-facing spectral data.",
    )
    parser.add_argument(
        "input", type=Path, help="WAV, AIFF, FLAC, MP3, M4A, or OGG input"
    )
    parser.add_argument("--mode", choices=MODE_ALIASES, default="spectral")
    parser.add_argument("--start", type=float, default=0.0, help="selection start in seconds")
    parser.add_argument("--end", type=float, help="selection end in seconds")
    parser.add_argument("--window", type=int, default=8192)
    parser.add_argument("--hop", type=int, default=1024)
    parser.add_argument("--min-frequency", type=float, default=30.0)
    parser.add_argument("--max-frequency", type=float, default=12_000.0)
    parser.add_argument("--threshold", type=float, default=-80.0, help="absolute dBFS floor")
    parser.add_argument("--max-partials", type=int, default=64)
    parser.add_argument("--min-duration", type=float, default=0.1)
    parser.add_argument("--a4", type=float, default=440.0)
    parser.add_argument("--edo", type=int, default=12, help="12, 24, 48, or arbitrary EDO")
    parser.add_argument("--spelling", choices=("sharps", "flats", "numeric"), default="sharps")
    parser.add_argument("--reduce", type=int, metavar="COUNT", help="export a strongest-partial reduction")
    parser.add_argument("--quantize", type=int, metavar="EDO", help="quantize only the reduced collection")
    parser.add_argument("--transpose", type=float, default=0.0, metavar="CENTS")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--text", type=Path)
    parser.add_argument("--midi", type=Path)
    parser.add_argument("--musicxml", type=Path)
    parser.add_argument("--wav", type=Path, help="additive resynthesis")
    parser.add_argument("--project", type=Path, help="save a .swork project")
    return parser


def _tuning(arguments: argparse.Namespace) -> TuningSettings:
    if arguments.edo == 12:
        display = PitchDisplay.TWELVE_TET
    elif arguments.edo == 24:
        display = PitchDisplay.QUARTER_TONE
    elif arguments.edo == 48:
        display = PitchDisplay.EIGHTH_TONE
    else:
        display = PitchDisplay.CUSTOM_EDO
    return TuningSettings(
        reference_frequency=arguments.a4,
        display=display,
        custom_edo=arguments.edo,
        spelling=PitchSpelling(arguments.spelling),
    )


def run(arguments: argparse.Namespace) -> int:
    audio = import_audio(arguments.input)
    end = audio.duration if arguments.end is None else arguments.end
    if not 0 <= arguments.start < end <= audio.duration + 1e-9:
        raise ValueError(f"Selection must lie within 0–{audio.duration:.6f} seconds")
    settings = AnalysisSettings(
        mode=MODE_ALIASES[arguments.mode],
        min_frequency=arguments.min_frequency,
        max_frequency=arguments.max_frequency,
        amplitude_threshold_db=arguments.threshold,
        max_partials=arguments.max_partials,
        minimum_partial_duration=arguments.min_duration,
        window_size=arguments.window,
        hop_size=arguments.hop,
    )
    tuning = _tuning(arguments)
    result = analyze_audio(audio, settings, tuning, arguments.start, end)

    reduced = []
    reduction_settings = ReductionSettings()
    if arguments.reduce:
        reduction_settings = ReductionSettings(
            maximum_pitches=arguments.reduce,
            transpose_cents=arguments.transpose,
            quantize_divisions=arguments.quantize,
            min_frequency=arguments.min_frequency,
            max_frequency=arguments.max_frequency,
            amplitude_threshold_db=arguments.threshold,
        )
        reduced = reduce_spectrum(result.tracks or result.peaks, reduction_settings, tuning)

    provenance = {"source_path": str(audio.source_path), "source_name": audio.display_name}
    if arguments.json:
        export_json(arguments.json, result, reduced_pitches=reduced, provenance=provenance)
    if arguments.csv:
        export_csv(arguments.csv, result, reduced_pitches=reduced, provenance=provenance)
    payload = reduced or result
    if arguments.text:
        export_pitch_list(arguments.text, payload, tuning=tuning)
    if arguments.midi:
        for warning in export_midi(arguments.midi, payload, tuning=tuning):
            print(f"warning: {warning}", file=sys.stderr)
    if arguments.musicxml:
        export_musicxml(arguments.musicxml, payload, tuning=tuning)
    if arguments.wav:
        if reduced:
            samples = synthesize_peaks(reduced, 2.0, audio.sample_rate)
        elif result.tracks:
            samples = synthesize_tracks(
                result.tracks,
                audio.sample_rate,
                start_time=result.region_start,
                end_time=result.region_end,
            )
        elif result.note_events:
            samples = synthesize_note_events(
                result.note_events,
                audio.sample_rate,
                start_time=result.region_start,
                end_time=result.region_end,
            )
        elif result.inferred_notes:
            samples = synthesize_peaks(result.inferred_notes, 2.0, audio.sample_rate)
        else:
            samples = synthesize_peaks(result.peaks, 2.0, audio.sample_rate)
        export_wav(arguments.wav, samples, audio.sample_rate)
    if arguments.project:
        save_project(
            arguments.project,
            ProjectData(
                audio=audio,
                settings=settings,
                tuning=tuning,
                result=result,
                selected_ranges=[(arguments.start, end)],
                reduction_settings=reduction_settings,
                reductions=reduced,
                metadata={"created_by": "spectral-workbench-cli"},
            ),
        )

    print(
        f"{audio.display_name}: {len(result.peaks)} measured peaks, "
        f"{len(result.tracks)} tracks, {len(result.note_events)} monophonic notes, "
        f"{len(result.inferred_notes)} experimental note hypotheses, {len(reduced)} reduced pitches"
    )
    if not any(
        (
            arguments.json,
            arguments.csv,
            arguments.text,
            arguments.midi,
            arguments.musicxml,
            arguments.wav,
            arguments.project,
        )
    ):
        print("No output option selected; analysis completed without writing files.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    try:
        return run(arguments)
    except Exception as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
