"""Versioned, portable ``.swork`` project containers.

Projects are ZIP files containing a human-readable ``project.json`` manifest,
an optional compressed ``analysis.npz`` for NumPy arrays, and embedded WAV audio
for recordings (or when embedding is explicitly requested).  External sources
retain both a path relative to the project and their original absolute path.
"""

from __future__ import annotations

import base64
import json
import math
import os
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from datetime import date, datetime
from enum import Enum
from io import BytesIO
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np

from .audio import (
    AudioError,
    _audio_from_wav_bytes,
    _audio_to_wav_bytes,
    import_audio,
)
from .models import (
    AnalysisMode,
    AnalysisResult,
    AnalysisSettings,
    AudioData,
    EvidenceKind,
    FundamentalCandidate,
    InferredNote,
    MonophonicPoint,
    NoteEvent,
    PartialPoint,
    PartialTrack,
    PitchDisplay,
    PitchLabel,
    PitchSpelling,
    ReducedPitch,
    ReductionSettings,
    SpectralPeak,
    SpectrogramData,
    TuningSettings,
)

PathLike: TypeAlias = str | os.PathLike[str]
PROJECT_EXTENSION = ".swork"
PROJECT_FORMAT = "spectral-workbench-project"
SCHEMA_VERSION = 1
MANIFEST_NAME = "project.json"
ANALYSIS_NAME = "analysis.npz"
EMBEDDED_AUDIO_NAME = "audio/recording.wav"


class ProjectError(RuntimeError):
    """Base error for project persistence."""


class ProjectFormatError(ProjectError):
    """Raised when a project archive is missing, corrupt, or incompatible."""


@dataclass(frozen=True, slots=True)
class ProjectWarning:
    """Structured, display-ready warning produced while opening a project."""

    code: str
    message: str
    path: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SourceReference:
    """Persisted provenance for external or embedded project audio."""

    kind: str
    display_name: str
    recorded: bool
    relative_path: str | None = None
    external_path: str | None = None
    embedded_path: str | None = None
    sample_rate: int | None = None
    channels: int | None = None
    frames: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_embedded(self) -> bool:
        return self.kind == "embedded" and self.embedded_path is not None


@dataclass(slots=True)
class ProjectData:
    """UI-neutral state saved in a Spectral Workbench project."""

    audio: AudioData | None = None
    settings: AnalysisSettings = field(default_factory=AnalysisSettings)
    tuning: TuningSettings = field(default_factory=TuningSettings)
    result: AnalysisResult | None = None
    selected_ranges: list[tuple[float, float]] = field(default_factory=list)
    reduction_settings: ReductionSettings = field(default_factory=ReductionSettings)
    reductions: list[ReducedPitch] = field(default_factory=list)
    manual_edits: dict[str, Any] = field(default_factory=dict)
    export_settings: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    source_reference: SourceReference | None = None
    warnings: list[ProjectWarning] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        normalized: list[tuple[float, float]] = []
        for start, end in self.selected_ranges:
            start_value = float(start)
            end_value = float(end)
            if start_value < 0 or end_value <= start_value:
                raise ValueError("Selected ranges must have non-negative, increasing times")
            normalized.append((start_value, end_value))
        self.selected_ranges = normalized

    @property
    def analysis_settings(self) -> AnalysisSettings:
        return self.settings

    @analysis_settings.setter
    def analysis_settings(self, value: AnalysisSettings) -> None:
        self.settings = value

    @property
    def tuning_settings(self) -> TuningSettings:
        return self.tuning

    @tuning_settings.setter
    def tuning_settings(self, value: TuningSettings) -> None:
        self.tuning = value

    @property
    def analysis_result(self) -> AnalysisResult | None:
        return self.result

    @analysis_result.setter
    def analysis_result(self, value: AnalysisResult | None) -> None:
        self.result = value

    @property
    def reduced_pitches(self) -> list[ReducedPitch]:
        return self.reductions

    @reduced_pitches.setter
    def reduced_pitches(self, value: list[ReducedPitch]) -> None:
        self.reductions = value

    @property
    def selection_start(self) -> float:
        return self.selected_ranges[0][0] if self.selected_ranges else 0.0

    @property
    def selection_end(self) -> float | None:
        return self.selected_ranges[0][1] if self.selected_ranges else None

    @property
    def missing_source(self) -> ProjectWarning | None:
        return next((warning for warning in self.warnings if warning.code == "missing-source"), None)

    @classmethod
    def from_mapping(cls, state: Mapping[str, Any]) -> ProjectData:
        """Normalize common application-state names into a ProjectData object."""

        aliases = {
            "analysis_settings": "settings",
            "tuning_settings": "tuning",
            "analysis_result": "result",
            "reduced_pitches": "reductions",
            "selections": "selected_ranges",
        }
        allowed = {item.name for item in fields(cls)}
        values: dict[str, Any] = {}
        extras: dict[str, Any] = {}
        for key, value in state.items():
            normalized = aliases.get(key, key)
            if normalized in allowed:
                values[normalized] = value
            elif normalized not in {"selection_start", "selection_end"}:
                extras[key] = value

        if "selected_ranges" not in values and state.get("selection_end") is not None:
            values["selected_ranges"] = [
                (float(state.get("selection_start", 0.0)), float(state["selection_end"]))
            ]
        metadata = dict(values.get("metadata", {}))
        if extras:
            metadata.setdefault("extra_state", {}).update(extras)
        values["metadata"] = metadata
        return cls(**values)


# Alternate names used by controller-oriented code.
Project = ProjectData
ProjectState = ProjectData


@dataclass(frozen=True, slots=True)
class ProjectLoadResult:
    project: ProjectData
    warnings: tuple[ProjectWarning, ...]

    def __iter__(self):
        yield self.project
        yield self.warnings


_DATACLASS_TYPES = {
    item.__name__: item
    for item in (
        AnalysisSettings,
        TuningSettings,
        PitchLabel,
        SpectralPeak,
        PartialPoint,
        PartialTrack,
        FundamentalCandidate,
        MonophonicPoint,
        NoteEvent,
        InferredNote,
        SpectrogramData,
        AnalysisResult,
        ReductionSettings,
        ReducedPitch,
    )
}
_ENUM_TYPES = {
    item.__name__: item
    for item in (AnalysisMode, EvidenceKind, PitchDisplay, PitchSpelling)
}


class _Encoder:
    def __init__(self) -> None:
        self.arrays: dict[str, np.ndarray[Any, Any]] = {}

    def encode(self, value: Any, hint: str = "array") -> Any:
        if isinstance(value, Enum):
            return {"$enum": type(value).__name__, "value": value.value}
        if isinstance(value, np.ndarray):
            key = f"{hint}_{len(self.arrays):04d}"
            self.arrays[key] = np.ascontiguousarray(value)
            return {"$npz": key}
        if isinstance(value, np.generic):
            return self.encode(value.item(), hint)
        if is_dataclass(value) and not isinstance(value, type):
            return {
                "$type": type(value).__name__,
                **{
                    item.name: self.encode(getattr(value, item.name), f"{hint}_{item.name}")
                    for item in fields(value)
                },
            }
        if isinstance(value, Path):
            return {"$path": str(value)}
        if isinstance(value, datetime):
            return {"$datetime": value.isoformat()}
        if isinstance(value, date):
            return {"$date": value.isoformat()}
        if isinstance(value, bytes):
            return {"$bytes": base64.b64encode(value).decode("ascii")}
        if isinstance(value, float) and not math.isfinite(value):
            if math.isnan(value):
                label = "nan"
            elif value > 0:
                label = "+inf"
            else:
                label = "-inf"
            return {"$float": label}
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, tuple):
            return {"$tuple": [self.encode(item, hint) for item in value]}
        if isinstance(value, set):
            return {"$set": [self.encode(item, hint) for item in value]}
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            return [self.encode(item, hint) for item in value]
        if isinstance(value, Mapping):
            return {str(key): self.encode(item, f"{hint}_{key}") for key, item in value.items()}
        raise TypeError(f"Project data cannot encode {type(value).__name__}")


def _decode(value: Any, arrays: Mapping[str, np.ndarray[Any, Any]]) -> Any:
    if isinstance(value, list):
        return [_decode(item, arrays) for item in value]
    if not isinstance(value, dict):
        return value
    if "$npz" in value:
        key = value["$npz"]
        if key not in arrays:
            raise ProjectFormatError(f"analysis.npz is missing array {key!r}")
        return np.ascontiguousarray(arrays[key].copy())
    if "$enum" in value:
        enum_type = _ENUM_TYPES.get(str(value["$enum"]))
        if enum_type is None:
            raise ProjectFormatError(f"Unknown project enum {value['$enum']!r}")
        return enum_type(value["value"])
    if "$type" in value:
        type_name = str(value["$type"])
        data_type = _DATACLASS_TYPES.get(type_name)
        if data_type is None:
            raise ProjectFormatError(f"Unknown project data type {type_name!r}")
        arguments = {
            key: _decode(item, arrays) for key, item in value.items() if key != "$type"
        }
        try:
            return data_type(**arguments)
        except (TypeError, ValueError) as exc:
            raise ProjectFormatError(f"Invalid {type_name} data: {exc}") from exc
    if "$path" in value:
        return Path(value["$path"])
    if "$datetime" in value:
        return datetime.fromisoformat(value["$datetime"])
    if "$date" in value:
        return date.fromisoformat(value["$date"])
    if "$bytes" in value:
        return base64.b64decode(value["$bytes"], validate=True)
    if "$float" in value:
        return {"nan": math.nan, "+inf": math.inf, "-inf": -math.inf}[value["$float"]]
    if "$tuple" in value:
        return tuple(_decode(item, arrays) for item in value["$tuple"])
    if "$set" in value:
        return {_decode(item, arrays) for item in value["$set"]}
    return {str(key): _decode(item, arrays) for key, item in value.items()}


def _normalize_project_path(path: PathLike) -> Path:
    destination = Path(path).expanduser()
    if destination.suffix.lower() != PROJECT_EXTENSION:
        destination = destination.with_suffix(PROJECT_EXTENSION)
    return destination.resolve()


def _relative_path(source: Path, project_directory: Path) -> str | None:
    try:
        return Path(os.path.relpath(source, project_directory)).as_posix()
    except (OSError, ValueError):
        return None


def _source_reference_for_save(
    project: ProjectData, destination: Path, embed_audio: bool | None
) -> tuple[SourceReference | None, bytes | None]:
    audio = project.audio
    if audio is None:
        reference = project.source_reference
        if reference is not None and reference.is_embedded:
            raise ProjectError("Embedded project audio is unavailable and cannot be re-saved")
        return reference, None

    should_embed = (
        bool(embed_audio)
        if embed_audio is not None
        else audio.recorded or audio.source_path is None
    )
    if should_embed:
        reference = SourceReference(
            kind="embedded",
            display_name=audio.display_name,
            recorded=audio.recorded,
            embedded_path=EMBEDDED_AUDIO_NAME,
            sample_rate=audio.sample_rate,
            channels=audio.channels,
            frames=audio.frames,
            metadata=dict(audio.metadata),
        )
        return reference, _audio_to_wav_bytes(audio, subtype="FLOAT")

    if audio.source_path is None:
        raise ProjectError("External project audio must have a source path")
    source = audio.source_path.expanduser().resolve()
    reference = SourceReference(
        kind="external",
        display_name=audio.display_name,
        recorded=audio.recorded,
        relative_path=_relative_path(source, destination.parent),
        external_path=str(source),
        sample_rate=audio.sample_rate,
        channels=audio.channels,
        frames=audio.frames,
        metadata=dict(audio.metadata),
    )
    return reference, None


def _project_payload(project: ProjectData, encoder: _Encoder) -> dict[str, Any]:
    return {
        "settings": encoder.encode(project.settings, "settings"),
        "tuning": encoder.encode(project.tuning, "tuning"),
        "result": encoder.encode(project.result, "result"),
        "selected_ranges": encoder.encode(project.selected_ranges, "selections"),
        "reduction_settings": encoder.encode(
            project.reduction_settings, "reduction_settings"
        ),
        "reductions": encoder.encode(project.reductions, "reductions"),
        "manual_edits": encoder.encode(project.manual_edits, "manual_edits"),
        "export_settings": encoder.encode(project.export_settings, "export_settings"),
        "metadata": encoder.encode(project.metadata, "metadata"),
    }


def _coerce_project(
    project: ProjectData | Mapping[str, Any] | None, state: Mapping[str, Any]
) -> ProjectData:
    if project is None:
        return ProjectData.from_mapping(state)
    if state:
        raise TypeError("Pass either a ProjectData object or project state keywords, not both")
    if isinstance(project, ProjectData):
        return project
    if isinstance(project, Mapping):
        return ProjectData.from_mapping(project)
    raise TypeError("project must be ProjectData or a mapping")


def save_project(
    path: PathLike | ProjectData | Mapping[str, Any],
    project: ProjectData | Mapping[str, Any] | PathLike | None = None,
    *,
    embed_audio: bool | None = None,
    **state: Any,
) -> Path:
    """Atomically write a versioned ``.swork`` ZIP container.

    ``save_project(path, project)`` is the preferred form.  For controller code,
    ``save_project(project, path)`` and keyword state such as
    ``save_project(path, audio=..., settings=...)`` are also accepted.
    """

    if isinstance(path, (ProjectData, Mapping)):
        if project is None or isinstance(project, (ProjectData, Mapping)):
            raise TypeError("When project is first, the second argument must be a path")
        path, project = project, path

    destination = _normalize_project_path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = _coerce_project(
        project if isinstance(project, (ProjectData, Mapping)) else None, state
    )
    encoder = _Encoder()
    reference, embedded_audio = _source_reference_for_save(
        data, destination, embed_audio
    )
    source_payload = encoder.encode(reference, "source") if reference else None
    # SourceReference is a persistence-layer type rather than a domain type, so
    # strip its tag and store it as ordinary human-readable JSON.
    if isinstance(source_payload, dict):
        source_payload.pop("$type", None)

    manifest = {
        "format": PROJECT_FORMAT,
        "schema_version": SCHEMA_VERSION,
        "source": source_payload,
        "analysis_archive": ANALYSIS_NAME if encoder.arrays else None,
        "project": _project_payload(data, encoder),
    }
    # _project_payload can add arrays after analysis_archive was first computed.
    manifest["analysis_archive"] = ANALYSIS_NAME if encoder.arrays else None
    try:
        manifest_data = json.dumps(
            manifest,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ProjectError(f"Project state is not serializable: {exc}") from exc

    analysis_data: bytes | None = None
    if encoder.arrays:
        output = BytesIO()
        np.savez_compressed(output, **encoder.arrays)
        analysis_data = output.getvalue()

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with zipfile.ZipFile(
            temporary, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
        ) as archive:
            archive.writestr(MANIFEST_NAME, manifest_data)
            if analysis_data is not None:
                archive.writestr(
                    zipfile.ZipInfo(ANALYSIS_NAME),
                    analysis_data,
                    compress_type=zipfile.ZIP_STORED,
                )
            if embedded_audio is not None:
                archive.writestr(EMBEDDED_AUDIO_NAME, embedded_audio)
        # Windows requires a writable descriptor for FlushFileBuffers/fsync.
        with temporary.open("r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def _read_manifest(archive: zipfile.ZipFile) -> dict[str, Any]:
    try:
        info = archive.getinfo(MANIFEST_NAME)
    except KeyError as exc:
        raise ProjectFormatError("The project archive has no project.json manifest") from exc
    if info.file_size > 16 * 1024 * 1024:
        raise ProjectFormatError("The project.json manifest is unexpectedly large")
    try:
        manifest = json.loads(archive.read(info).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProjectFormatError(f"project.json is invalid: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ProjectFormatError("project.json must contain an object")
    if manifest.get("format") != PROJECT_FORMAT:
        raise ProjectFormatError("This is not a Spectral Workbench project")
    version = manifest.get("schema_version")
    if not isinstance(version, int):
        raise ProjectFormatError("The project schema version is missing")
    if version > SCHEMA_VERSION:
        raise ProjectFormatError(
            f"Project schema {version} is newer than supported schema {SCHEMA_VERSION}"
        )
    if version < 1:
        raise ProjectFormatError(f"Unsupported project schema version {version}")
    return manifest


def _read_arrays(
    archive: zipfile.ZipFile, manifest: Mapping[str, Any]
) -> dict[str, np.ndarray[Any, Any]]:
    name = manifest.get("analysis_archive")
    if name is None:
        return {}
    if name != ANALYSIS_NAME:
        raise ProjectFormatError(f"Unexpected analysis archive name {name!r}")
    try:
        raw = archive.read(ANALYSIS_NAME)
    except KeyError as exc:
        raise ProjectFormatError("project.json refers to missing analysis.npz") from exc
    try:
        with np.load(BytesIO(raw), allow_pickle=False) as stored:
            return {key: np.ascontiguousarray(stored[key].copy()) for key in stored.files}
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise ProjectFormatError(f"analysis.npz is invalid: {exc}") from exc


def _source_reference_from_manifest(
    payload: Any, arrays: Mapping[str, np.ndarray[Any, Any]]
) -> SourceReference | None:
    if payload is None:
        return None
    decoded = _decode(payload, arrays)
    if not isinstance(decoded, dict):
        raise ProjectFormatError("The project source entry must be an object")
    allowed = {item.name for item in fields(SourceReference)}
    arguments = {key: value for key, value in decoded.items() if key in allowed}
    try:
        return SourceReference(**arguments)
    except (TypeError, ValueError) as exc:
        raise ProjectFormatError(f"Invalid project source data: {exc}") from exc


def _load_source(
    archive: zipfile.ZipFile,
    project_path: Path,
    reference: SourceReference | None,
) -> tuple[AudioData | None, list[ProjectWarning]]:
    if reference is None:
        return None, []
    warnings: list[ProjectWarning] = []
    if reference.is_embedded:
        try:
            audio_bytes = archive.read(reference.embedded_path or EMBEDDED_AUDIO_NAME)
        except KeyError:
            warning = ProjectWarning(
                code="missing-embedded-audio",
                message="The project is missing its embedded recorded audio.",
                path=reference.embedded_path,
            )
            return None, [warning]
        try:
            audio = _audio_from_wav_bytes(
                audio_bytes,
                display_name=reference.display_name,
                metadata=reference.metadata,
            )
            audio.recorded = reference.recorded
            return audio, warnings
        except AudioError as exc:
            warning = ProjectWarning(
                code="embedded-audio-error",
                message=f"The embedded recorded audio could not be opened: {exc}",
                path=reference.embedded_path,
            )
            return None, [warning]

    candidates: list[Path] = []
    if reference.relative_path:
        candidates.append((project_path.parent / reference.relative_path).resolve())
    if reference.external_path:
        candidates.append(Path(reference.external_path).expanduser().resolve())
    unique_candidates = list(dict.fromkeys(candidates))
    source = next((candidate for candidate in unique_candidates if candidate.is_file()), None)
    if source is None:
        tried = [str(candidate) for candidate in unique_candidates]
        path = reference.external_path or reference.relative_path
        warning = ProjectWarning(
            code="missing-source",
            message=(
                f"The source audio for {reference.display_name!r} was moved or deleted. "
                "Relink the source file to restore playback and reanalysis."
            ),
            path=path,
            details={"relative_path": reference.relative_path, "tried_paths": tried},
        )
        return None, [warning]
    try:
        audio = import_audio(source)
    except (AudioError, OSError) as exc:
        warning = ProjectWarning(
            code="source-load-error",
            message=f"The source audio exists but could not be opened: {exc}",
            path=str(source),
        )
        return None, [warning]
    audio.display_name = reference.display_name
    audio.recorded = reference.recorded
    audio.metadata = {**audio.metadata, **reference.metadata}
    return audio, warnings


def _project_from_payload(
    payload: Any, arrays: Mapping[str, np.ndarray[Any, Any]]
) -> ProjectData:
    if not isinstance(payload, dict):
        raise ProjectFormatError("The project state must be an object")
    decoded = _decode(payload, arrays)
    if not isinstance(decoded, dict):
        raise ProjectFormatError("The decoded project state must be an object")
    try:
        return ProjectData(
            settings=decoded.get("settings", AnalysisSettings()),
            tuning=decoded.get("tuning", TuningSettings()),
            result=decoded.get("result"),
            selected_ranges=[tuple(item) for item in decoded.get("selected_ranges", [])],
            reduction_settings=decoded.get("reduction_settings", ReductionSettings()),
            reductions=list(decoded.get("reductions", [])),
            manual_edits=dict(decoded.get("manual_edits", {})),
            export_settings=dict(decoded.get("export_settings", {})),
            metadata=dict(decoded.get("metadata", {})),
        )
    except (TypeError, ValueError) as exc:
        raise ProjectFormatError(f"Invalid project state: {exc}") from exc


def load_project(path: PathLike) -> ProjectData:
    """Open a project and return state plus structured non-fatal warnings."""

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    try:
        with zipfile.ZipFile(source, mode="r") as archive:
            manifest = _read_manifest(archive)
            arrays = _read_arrays(archive, manifest)
            project = _project_from_payload(manifest.get("project"), arrays)
            reference = _source_reference_from_manifest(manifest.get("source"), arrays)
            audio, warnings = _load_source(archive, source, reference)
    except zipfile.BadZipFile as exc:
        raise ProjectFormatError(f"{source.name} is not a valid project archive") from exc

    project.audio = audio
    project.source_reference = reference
    project.warnings = warnings
    return project


def load_project_result(path: PathLike) -> ProjectLoadResult:
    project = load_project(path)
    return ProjectLoadResult(project=project, warnings=tuple(project.warnings))


def relink_source(project: ProjectData, source_path: PathLike) -> AudioData:
    """Attach a moved external source to loaded state without rewriting it."""

    audio = import_audio(source_path)
    if project.source_reference is not None:
        audio.display_name = project.source_reference.display_name
        audio.metadata = {**audio.metadata, **project.source_reference.metadata}
    project.audio = audio
    project.source_reference = SourceReference(
        kind="external",
        display_name=audio.display_name,
        recorded=audio.recorded,
        external_path=str(audio.source_path) if audio.source_path else None,
        sample_rate=audio.sample_rate,
        channels=audio.channels,
        frames=audio.frames,
        metadata=dict(audio.metadata),
    )
    project.warnings = [warning for warning in project.warnings if warning.code != "missing-source"]
    return audio


__all__ = [
    "ANALYSIS_NAME",
    "EMBEDDED_AUDIO_NAME",
    "MANIFEST_NAME",
    "PROJECT_EXTENSION",
    "PROJECT_FORMAT",
    "Project",
    "ProjectData",
    "ProjectError",
    "ProjectFormatError",
    "ProjectLoadResult",
    "ProjectState",
    "ProjectWarning",
    "SCHEMA_VERSION",
    "SourceReference",
    "load_project",
    "load_project_result",
    "relink_source",
    "save_project",
]
