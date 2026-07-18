from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from spectral_workbench import audio as audio_module
from spectral_workbench import project as project_module
from spectral_workbench.audio import (
    AudioImportError,
    AudioPlayer,
    MicrophoneRecorder,
    PlaybackState,
    RecorderState,
    import_audio,
    list_input_devices,
    resample_for_analysis,
    save_wav,
)
from spectral_workbench.models import (
    AnalysisResult,
    AnalysisSettings,
    AudioData,
    PartialPoint,
    PartialTrack,
    PitchDisplay,
    ReducedPitch,
    ReductionSettings,
    SpectralPeak,
    SpectrogramData,
    TuningSettings,
)
from spectral_workbench.project import (
    ANALYSIS_NAME,
    EMBEDDED_AUDIO_NAME,
    MANIFEST_NAME,
    PROJECT_FORMAT,
    SCHEMA_VERSION,
    ProjectData,
    ProjectFormatError,
    load_project,
    save_project,
)


class AudioImportTests(unittest.TestCase):
    def test_soundfile_import_preserves_channels_and_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "stereo.flac"
            source.write_bytes(b"fixture")
            decoded = np.array([[0.1, -0.2], [0.3, 0.4]], dtype=np.float32)
            with (
                mock.patch.object(
                    audio_module,
                    "_decode_with_soundfile",
                    return_value=(decoded, 48_000, {"decoder": "soundfile"}),
                ) as soundfile_decode,
                mock.patch.object(audio_module, "_decode_with_pyav") as pyav_decode,
            ):
                audio = import_audio(source)

            soundfile_decode.assert_called_once_with(source.resolve())
            pyav_decode.assert_not_called()
            self.assertEqual(audio.channels, 2)
            self.assertEqual(audio.sample_rate, 48_000)
            self.assertEqual(audio.source_path, source.resolve())
            np.testing.assert_array_equal(audio.samples, decoded)

    def test_pyav_is_the_import_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "clip.m4a"
            source.write_bytes(b"fixture")
            decoded = np.array([[0.25], [-0.25]], dtype=np.float32)
            with (
                mock.patch.object(
                    audio_module,
                    "_decode_with_soundfile",
                    side_effect=AudioImportError("unsupported"),
                ),
                mock.patch.object(
                    audio_module,
                    "_decode_with_pyav",
                    return_value=(decoded, 44_100, {"decoder": "pyav"}),
                ) as pyav_decode,
            ):
                audio = import_audio(source)

            pyav_decode.assert_called_once_with(source.resolve())
            self.assertEqual(audio.metadata["decoder"], "pyav")
            self.assertEqual(audio.channels, 1)

    def test_resampling_creates_a_separate_mono_analysis_buffer(self) -> None:
        samples = np.column_stack(
            (
                np.linspace(-0.8, 0.8, 16, dtype=np.float32),
                np.linspace(0.4, -0.4, 16, dtype=np.float32),
            )
        )
        original = samples.copy()
        audio = AudioData(samples=samples, sample_rate=16_000)
        analysis, sample_rate = resample_for_analysis(audio, 8_000)

        self.assertEqual(sample_rate, 8_000)
        self.assertEqual(analysis.ndim, 1)
        self.assertEqual(len(analysis), 8)
        self.assertEqual(analysis.dtype, np.float32)
        np.testing.assert_array_equal(audio.samples, original)
        self.assertFalse(np.shares_memory(analysis, audio.samples))

    def test_input_device_listing_filters_output_only_devices(self) -> None:
        backend = SimpleNamespace(
            query_devices=lambda: [
                {
                    "name": "Speakers",
                    "max_input_channels": 0,
                    "default_samplerate": 48_000,
                    "hostapi": 0,
                },
                {
                    "name": "Microphone",
                    "max_input_channels": 2,
                    "default_samplerate": 44_100,
                    "hostapi": 1,
                },
            ],
            default=SimpleNamespace(device=(1, 0)),
        )
        with mock.patch.object(audio_module, "_load_module", return_value=backend):
            devices = list_input_devices()

        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0].name, "Microphone")
        self.assertEqual(devices[0]["index"], 1)
        self.assertTrue(devices[0].is_default)

    def test_save_wav_is_atomic_and_keeps_stereo_samples(self) -> None:
        audio = AudioData(
            samples=np.array([[0.1, -0.1], [0.5, -0.5]], dtype=np.float32),
            sample_rate=48_000,
            recorded=True,
        )
        with tempfile.TemporaryDirectory() as directory:
            output = save_wav(audio, Path(directory) / "recording")
            payload = output.read_bytes()

        self.assertEqual(output.suffix, ".wav")
        self.assertEqual(payload[:4], b"RIFF")
        self.assertEqual(payload[8:12], b"WAVE")


class _FakeInputStream:
    instances: list[_FakeInputStream] = []

    def __init__(self, **kwargs: object) -> None:
        self.callback = kwargs["callback"]
        self.starts = 0
        self.stops = 0
        self.closed = False
        self.__class__.instances.append(self)

    def start(self) -> None:
        self.starts += 1
        amplitude = 1.0 if self.starts == 1 else 0.25
        block = np.full((4, 2), amplitude, dtype=np.float32)
        self.callback(block, len(block), None, None)

    def stop(self) -> None:
        self.stops += 1

    def close(self) -> None:
        self.closed = True


class _FakeOutputStream:
    instance: _FakeOutputStream | None = None

    def __init__(self, **kwargs: object) -> None:
        self.callback = kwargs["callback"]
        self.finished_callback = kwargs["finished_callback"]
        self.started = False
        self.stopped = False
        self.closed = False
        self.__class__.instance = self

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


class RecordingPlaybackTests(unittest.TestCase):
    def test_record_pause_resume_stop_and_off_callback_metering(self) -> None:
        levels: list[float] = []
        clips: list[bool] = []
        recorder = MicrophoneRecorder(
            sample_rate=8_000,
            channels=2,
            stream_factory=_FakeInputStream,
            level_callback=levels.append,
            clipping_callback=clips.append,
        )

        recorder.start()
        self.assertEqual(recorder.state, RecorderState.RECORDING)
        recorder.pause()
        self.assertEqual(recorder.state, RecorderState.PAUSED)
        recorder.resume()
        result = recorder.stop(display_name="Take 1")

        self.assertEqual(recorder.state, RecorderState.STOPPED)
        self.assertEqual(result.frames, 8)
        self.assertEqual(result.channels, 2)
        self.assertTrue(result.recorded)
        self.assertEqual(result.display_name, "Take 1")
        self.assertEqual(levels, [1.0, 0.25])
        self.assertEqual(clips, [True])
        self.assertTrue(_FakeInputStream.instances[-1].closed)

    def test_player_loops_the_selected_region(self) -> None:
        samples = (np.arange(6, dtype=np.float32) / 10.0)[:, None]
        audio = AudioData(samples=samples, sample_rate=10)
        player = AudioPlayer(audio, stream_factory=_FakeOutputStream)
        player.play(start_time=0.1, end_time=0.4, loop=True)

        output = np.empty((5, 1), dtype=np.float32)
        assert _FakeOutputStream.instance is not None
        _FakeOutputStream.instance.callback(output, 5, None, None)

        np.testing.assert_allclose(output[:, 0], [0.1, 0.2, 0.3, 0.1, 0.2])
        self.assertEqual(player.state, PlaybackState.PLAYING)
        self.assertAlmostEqual(player.position_seconds, 0.3)
        player.pause()
        self.assertEqual(player.state, PlaybackState.PAUSED)
        player.resume()
        player.stop()
        self.assertEqual(player.state, PlaybackState.STOPPED)


def _analysis_result() -> AnalysisResult:
    settings = AnalysisSettings(max_partials=17)
    tuning = TuningSettings(reference_frequency=442.0, display=PitchDisplay.QUARTER_TONE)
    spectrogram = SpectrogramData(
        times=np.array([0.0, 0.01], dtype=np.float32),
        frequencies=np.array([220.0, 440.0], dtype=np.float32),
        magnitude_db=np.array([[-30.0, -12.0], [-22.0, -9.0]], dtype=np.float32),
        window_size=1024,
        hop_size=256,
    )
    peak = SpectralPeak(
        frame_index=0,
        time_s=0.0,
        frequency_hz=442.0,
        amplitude_db=-9.0,
        confidence=0.95,
        label_override="A4 exact",
    )
    track = PartialTrack(
        points=[PartialPoint(0, 0.0, 442.0, -9.0, 0.95, peak_id=peak.id)],
        label_override="manual A",
        user_edited=True,
    )
    return AnalysisResult(
        settings=settings,
        tuning=tuning,
        region_start=0.0,
        region_end=0.2,
        spectrogram=spectrogram,
        peaks=[peak],
        tracks=[track],
        analysis_notes=["manual fundamental retained"],
    )


class ProjectTests(unittest.TestCase):
    def test_recorded_project_round_trip_preserves_analysis_and_edits(self) -> None:
        audio = AudioData(
            samples=np.array([[0.1, -0.1], [0.2, -0.2], [0.3, -0.3]], dtype=np.float32),
            sample_rate=48_000,
            display_name="Bell take",
            recorded=True,
        )
        reduction = ReducedPitch(
            source_ids=["track_1"],
            original_frequency_hz=442.0,
            transformed_frequency_hz=440.0,
            amplitude_db=-9.0,
            stability=0.9,
            operations=["quantized to 12-EDO"],
        )
        state = ProjectData(
            audio=audio,
            settings=AnalysisSettings(max_partials=17),
            tuning=TuningSettings(reference_frequency=442.0),
            result=_analysis_result(),
            selected_ranges=[(0.01, 0.2)],
            reduction_settings=ReductionSettings(maximum_pitches=5),
            reductions=[reduction],
            manual_edits={"deleted_peak_ids": ["peak_false"], "fundamental_hz": 110.5},
            export_settings={"csv": {"include_hidden": False}, "midi_bend_range": 2},
        )

        with tempfile.TemporaryDirectory() as directory:
            output = save_project(Path(directory) / "bell", state)
            with zipfile.ZipFile(output) as archive:
                names = set(archive.namelist())
                manifest = json.loads(archive.read(MANIFEST_NAME))
            loaded = load_project(output)

        self.assertEqual(output.suffix, ".swork")
        self.assertEqual(names, {MANIFEST_NAME, ANALYSIS_NAME, EMBEDDED_AUDIO_NAME})
        self.assertEqual(manifest["schema_version"], SCHEMA_VERSION)
        self.assertEqual(manifest["source"]["kind"], "embedded")
        self.assertEqual(loaded.settings.max_partials, 17)
        self.assertEqual(loaded.tuning.reference_frequency, 442.0)
        self.assertEqual(loaded.selected_ranges, [(0.01, 0.2)])
        self.assertTrue(loaded.result.tracks[0].user_edited)
        self.assertEqual(loaded.result.tracks[0].label_override, "manual A")
        np.testing.assert_array_equal(
            loaded.result.spectrogram.magnitude_db,
            state.result.spectrogram.magnitude_db,
        )
        np.testing.assert_allclose(loaded.audio.samples, audio.samples)
        self.assertEqual(loaded.reductions[0].original_frequency_hz, 442.0)
        self.assertEqual(loaded.reductions[0].operations, ["quantized to 12-EDO"])
        self.assertEqual(loaded.manual_edits["fundamental_hz"], 110.5)
        self.assertEqual(loaded.export_settings["midi_bend_range"], 2)
        self.assertEqual(loaded.warnings, [])

    def test_external_source_paths_and_missing_source_warning(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.wav"
            source.write_bytes(b"source fixture")
            audio = AudioData(
                samples=np.zeros((8, 1), dtype=np.float32),
                sample_rate=44_100,
                source_path=source,
                display_name="Moved source",
            )
            output = save_project(root / "session.swork", ProjectData(audio=audio))
            with zipfile.ZipFile(output) as archive:
                manifest = json.loads(archive.read(MANIFEST_NAME))
            source.unlink()
            loaded = load_project(output)

        self.assertEqual(manifest["source"]["kind"], "external")
        self.assertEqual(manifest["source"]["relative_path"], "source.wav")
        self.assertEqual(Path(manifest["source"]["external_path"]).name, "source.wav")
        self.assertIsNone(loaded.audio)
        self.assertIsNotNone(loaded.missing_source)
        self.assertEqual(loaded.missing_source.code, "missing-source")
        self.assertIn("tried_paths", loaded.missing_source.details)

    def test_existing_project_is_unchanged_when_atomic_replace_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "safe.swork"
            output.write_bytes(b"existing project")
            state = ProjectData(
                audio=AudioData(
                    samples=np.zeros((2, 1), dtype=np.float32),
                    sample_rate=8_000,
                    recorded=True,
                )
            )
            with (
                mock.patch.object(project_module.os, "replace", side_effect=OSError("busy")),
                self.assertRaises(OSError),
            ):
                save_project(output, state)

            self.assertEqual(output.read_bytes(), b"existing project")
            self.assertEqual(list(Path(directory).glob(".safe.swork.*.tmp")), [])

    def test_newer_project_schema_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "future.swork"
            manifest = {
                "format": PROJECT_FORMAT,
                "schema_version": SCHEMA_VERSION + 1,
                "source": None,
                "analysis_archive": None,
                "project": {},
            }
            with zipfile.ZipFile(output, "w") as archive:
                archive.writestr(MANIFEST_NAME, json.dumps(manifest))
            with self.assertRaises(ProjectFormatError):
                load_project(output)

    def test_audio_and_project_modules_do_not_import_qt(self) -> None:
        audio_source = Path(audio_module.__file__).read_text(encoding="utf-8")
        project_source = Path(project_module.__file__).read_text(encoding="utf-8")
        self.assertNotIn("PySide6", audio_source)
        self.assertNotIn("PySide6", project_source)


def test_cc0_recorded_piano_fixture_imports_through_codec_fallback() -> None:
    source = Path(__file__).parent / "fixtures" / "recorded_piano_c_d_e.ogg"
    audio = import_audio(source)
    assert audio.sample_rate == 44_100
    assert audio.channels == 2
    assert audio.duration == pytest.approx(1.453, abs=0.01)
    assert float(np.max(np.abs(audio.samples))) > 0.1


if __name__ == "__main__":
    unittest.main()
