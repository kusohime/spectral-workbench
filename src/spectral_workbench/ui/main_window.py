"""Single-window desktop workflow for Spectral Workbench."""

from __future__ import annotations

import math
import traceback
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..audio import (
    AudioError,
    AudioPlayer,
    InputDevice,
    MicrophoneRecorder,
    PlaybackState,
    RecorderState,
    import_audio,
    list_input_devices,
    save_wav,
)
from ..dsp import analyze_audio, apply_harmonic_interpretation
from ..exporters import (
    export_csv,
    export_json,
    export_midi,
    export_musicxml,
    export_pitch_list,
    export_wav,
)
from ..models import (
    AnalysisMode,
    AnalysisResult,
    AnalysisSettings,
    AudioData,
    InferredNote,
    NoteEvent,
    PartialTrack,
    PitchDisplay,
    PitchSpelling,
    ReducedPitch,
    ReductionSettings,
    SpectralPeak,
    TuningSettings,
)
from ..pitch import describe_frequency
from ..project import ProjectData, load_project, relink_source, save_project
from ..reduction import reduce_spectrum
from ..synthesis import synthesize_note_events, synthesize_peaks, synthesize_tracks
from .styles import DARK_STYLESHEET
from .widgets import (
    AudioDisplay,
    CollapsibleSection,
    LevelMeter,
    PitchStackView,
    ResultsTable,
    SpectrumPanel,
)


class AnalysisSignals(QtCore.QObject):
    finished = QtCore.Signal(int, object)
    failed = QtCore.Signal(int, str, str)


class AnalysisTask(QtCore.QRunnable):
    """A stale-result-safe background analysis job."""

    def __init__(
        self,
        generation: int,
        audio: AudioData,
        settings: AnalysisSettings,
        tuning: TuningSettings,
        start: float,
        end: float,
    ) -> None:
        super().__init__()
        self.generation = generation
        self.audio = audio
        self.settings = settings
        self.tuning = tuning
        self.start = start
        self.end = end
        self.signals = AnalysisSignals()

    @QtCore.Slot()
    def run(self) -> None:
        try:
            result = analyze_audio(
                self.audio,
                self.settings,
                self.tuning,
                self.start,
                self.end,
            )
        except Exception as exc:  # surfaced in the main thread
            self.signals.failed.emit(self.generation, str(exc), traceback.format_exc())
            return
        self.signals.finished.emit(self.generation, result)


class UiBridge(QtCore.QObject):
    meter = QtCore.Signal(float, bool)
    playbackFinished = QtCore.Signal()


class MainWindow(QtWidgets.QMainWindow):
    """Composer-facing analysis, correction, reduction, and export workbench."""

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        discover_devices: bool = True,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("mainWindow")
        self.setWindowTitle("Spectral Workbench")
        self.resize(1480, 930)
        self.setMinimumSize(1060, 700)
        self.setStyleSheet(DARK_STYLESHEET)

        self.audio: AudioData | None = None
        self.result: AnalysisResult | None = None
        self.reduced_pitches: list[ReducedPitch] = []
        self.settings = AnalysisSettings()
        self.tuning = TuningSettings()
        self.reduction_settings = ReductionSettings()
        self.current_project_path: Path | None = None
        self.last_recording_path: Path | None = None
        self.recorder: MicrophoneRecorder | None = None
        self.player = AudioPlayer(finished_callback=self._playback_finished_from_thread)
        self.thread_pool = QtCore.QThreadPool.globalInstance()
        self.analysis_generation = 0
        self.analysis_tasks: set[AnalysisTask] = set()
        self._syncing_controls = False
        self.ui_bridge = UiBridge()
        self.ui_bridge.meter.connect(self._update_meter)
        self.ui_bridge.playbackFinished.connect(self._playback_finished)

        self._build_actions()
        self._build_menus()
        self._build_interface()
        self._wire_signals()
        self._sync_controls_from_state()
        self._update_mode_explanation()
        self._update_enabled_state()
        if discover_devices:
            QtCore.QTimer.singleShot(0, self.refresh_input_devices)

        self.playhead_timer = QtCore.QTimer(self)
        self.playhead_timer.setInterval(50)
        self.playhead_timer.timeout.connect(self._update_playhead)
        self.playhead_timer.start()

    # ------------------------------------------------------------------ setup
    def _build_actions(self) -> None:
        self.import_action = QtGui.QAction("Import audio…", self)
        self.import_action.setShortcut(QtGui.QKeySequence.StandardKey.Open)
        self.open_project_action = QtGui.QAction("Open project…", self)
        self.open_project_action.setShortcut("Ctrl+Shift+O")
        self.save_project_action = QtGui.QAction("Save project", self)
        self.save_project_action.setShortcut(QtGui.QKeySequence.StandardKey.Save)
        self.save_project_as_action = QtGui.QAction("Save project as…", self)
        self.save_project_as_action.setShortcut(QtGui.QKeySequence.StandardKey.SaveAs)
        self.exit_action = QtGui.QAction("Exit", self)
        self.exit_action.setShortcut(QtGui.QKeySequence.StandardKey.Quit)

        self.export_csv_action = QtGui.QAction("CSV data…", self)
        self.export_json_action = QtGui.QAction("Complete JSON…", self)
        self.export_text_action = QtGui.QAction("Plain-text pitch list…", self)
        self.export_png_action = QtGui.QAction("Annotated spectrogram image…", self)
        self.export_midi_action = QtGui.QAction("Microtonal MIDI…", self)
        self.export_xml_action = QtGui.QAction("MusicXML pitch stack…", self)
        self.export_wav_action = QtGui.QAction("Resynthesized WAV…", self)
        self.about_action = QtGui.QAction("About Spectral Workbench", self)

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        file_menu.addAction(self.import_action)
        file_menu.addSeparator()
        file_menu.addAction(self.open_project_action)
        file_menu.addAction(self.save_project_action)
        file_menu.addAction(self.save_project_as_action)
        file_menu.addSeparator()
        file_menu.addAction(self.exit_action)
        export_menu = self.menuBar().addMenu("&Export")
        for action in (
            self.export_csv_action,
            self.export_json_action,
            self.export_text_action,
            self.export_png_action,
            self.export_midi_action,
            self.export_xml_action,
            self.export_wav_action,
        ):
            export_menu.addAction(action)
        help_menu = self.menuBar().addMenu("&Help")
        help_menu.addAction(self.about_action)

    def _button(
        self,
        text: str,
        object_name: str,
        *,
        primary: bool = False,
        tooltip: str = "",
    ) -> QtWidgets.QPushButton:
        button = QtWidgets.QPushButton(text)
        button.setObjectName("primary" if primary else object_name)
        button.setProperty("controlName", object_name)
        if tooltip:
            button.setToolTip(tooltip)
        return button

    def _build_interface(self) -> None:
        central = QtWidgets.QWidget()
        outer = QtWidgets.QVBoxLayout(central)
        outer.setContentsMargins(8, 7, 8, 7)
        outer.setSpacing(7)
        outer.addWidget(self._build_top_bar())

        main_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        main_splitter.setObjectName("mainSplitter")
        work_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.audio_display = AudioDisplay()
        work_splitter.addWidget(self.audio_display)

        self.result_tabs = QtWidgets.QTabWidget()
        self.result_tabs.setObjectName("resultViews")
        self.spectrum_panel = SpectrumPanel()
        self.results_table = ResultsTable()
        self.pitch_stack = PitchStackView()
        self.result_tabs.addTab(self.spectrum_panel, "Spectrum slice")
        self.result_tabs.addTab(self.results_table, "Frequencies & pitches")
        self.result_tabs.addTab(self.pitch_stack, "Pitch stack")
        work_splitter.addWidget(self.result_tabs)
        work_splitter.setStretchFactor(0, 3)
        work_splitter.setStretchFactor(1, 2)
        work_splitter.setSizes([560, 300])

        settings_scroll = QtWidgets.QScrollArea()
        settings_scroll.setObjectName("settingsScroll")
        settings_scroll.setWidgetResizable(True)
        settings_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        settings_scroll.setMinimumWidth(310)
        settings_scroll.setMaximumWidth(390)
        settings_scroll.setWidget(self._build_settings_panel())

        main_splitter.addWidget(work_splitter)
        main_splitter.addWidget(settings_scroll)
        main_splitter.setStretchFactor(0, 1)
        main_splitter.setStretchFactor(1, 0)
        main_splitter.setSizes([1120, 340])
        outer.addWidget(main_splitter, 1)
        self.setCentralWidget(central)

        self.status_label = QtWidgets.QLabel("Ready — audio stays on this computer")
        self.statusBar().addWidget(self.status_label, 1)
        self.cursor_label = QtWidgets.QLabel("Cursor: —")
        self.statusBar().addPermanentWidget(self.cursor_label)
        self.busy = QtWidgets.QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setFixedWidth(110)
        self.busy.hide()
        self.statusBar().addPermanentWidget(self.busy)

        self.playhead_wave = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#f1d58a", width=1.2))
        self.playhead_spec = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#f1d58a", width=1.2))
        self.playhead_wave.hide()
        self.playhead_spec.hide()
        self.audio_display.waveform_plot.addItem(self.playhead_wave, ignoreBounds=True)
        self.audio_display.spectrogram_plot.addItem(self.playhead_spec, ignoreBounds=True)

    def _build_top_bar(self) -> QtWidgets.QWidget:
        frame = QtWidgets.QFrame()
        frame.setObjectName("card")
        layout = QtWidgets.QGridLayout(frame)
        layout.setContentsMargins(8, 7, 8, 7)
        layout.setHorizontalSpacing(6)
        layout.setVerticalSpacing(5)

        self.import_button = self._button("Import audio", "importButton")
        self.open_project_button = self._button("Open project", "openProjectButton")
        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.setObjectName("modeCombo")
        self.mode_combo.addItem("Spectral-partial analysis", AnalysisMode.SPECTRAL)
        self.mode_combo.addItem("Monophonic pitch tracking", AnalysisMode.MONOPHONIC)
        self.mode_combo.addItem("Experimental polyphonic notes", AnalysisMode.POLYPHONIC)
        self.analyze_button = self._button("Analyze selection", "analyzeButton", primary=True)
        self.analyze_button.setShortcut("Ctrl+Return")

        layout.addWidget(self.import_button, 0, 0)
        layout.addWidget(self.open_project_button, 0, 1)
        layout.addWidget(self.mode_combo, 0, 2, 1, 2)
        layout.addWidget(self.analyze_button, 0, 4)

        self.play_button = self._button("▶ Source", "playButton")
        self.pause_play_button = self._button("Pause", "pausePlayButton")
        self.stop_play_button = self._button("Stop", "stopPlayButton")
        self.loop_checkbox = QtWidgets.QCheckBox("Loop selection")
        self.loop_checkbox.setObjectName("loopSelection")
        layout.addWidget(self.play_button, 0, 6)
        layout.addWidget(self.pause_play_button, 0, 7)
        layout.addWidget(self.stop_play_button, 0, 8)
        layout.addWidget(self.loop_checkbox, 0, 9)

        self.device_combo = QtWidgets.QComboBox()
        self.device_combo.setObjectName("inputDeviceCombo")
        self.device_combo.setMinimumWidth(185)
        self.refresh_devices_button = self._button("↻", "refreshDevicesButton", tooltip="Refresh microphones")
        self.refresh_devices_button.setFixedWidth(32)
        self.level_meter = LevelMeter()
        self.clip_label = QtWidgets.QLabel("")
        self.clip_label.setObjectName("error")
        self.clip_label.setFixedWidth(34)
        self.record_button = self._button("● Record", "recordButton")
        self.record_button.setObjectName("record")
        self.pause_record_button = self._button("Pause", "pauseRecordButton")
        self.resume_record_button = self._button("Resume", "resumeRecordButton")
        self.stop_record_button = self._button("Stop", "stopRecordButton")
        self.save_recording_button = self._button("Save original…", "saveRecordingButton")
        self.analyze_after_record = QtWidgets.QCheckBox("Analyze after stop")
        self.analyze_after_record.setChecked(True)

        microphone_label = QtWidgets.QLabel("Microphone")
        microphone_label.setObjectName("muted")
        layout.addWidget(microphone_label, 1, 0)
        layout.addWidget(self.device_combo, 1, 1, 1, 2)
        layout.addWidget(self.refresh_devices_button, 1, 3)
        layout.addWidget(self.level_meter, 1, 4)
        layout.addWidget(self.clip_label, 1, 5)
        layout.addWidget(self.record_button, 1, 6)
        layout.addWidget(self.pause_record_button, 1, 7)
        layout.addWidget(self.resume_record_button, 1, 8)
        layout.addWidget(self.stop_record_button, 1, 9)
        layout.addWidget(self.save_recording_button, 1, 10)
        layout.addWidget(self.analyze_after_record, 1, 11)
        layout.setColumnStretch(2, 1)
        layout.setColumnStretch(11, 1)
        return frame

    def _spin(
        self,
        minimum: float,
        maximum: float,
        value: float,
        *,
        decimals: int = 1,
        step: float = 1.0,
        suffix: str = "",
    ) -> QtWidgets.QDoubleSpinBox:
        widget = QtWidgets.QDoubleSpinBox()
        widget.setRange(minimum, maximum)
        widget.setDecimals(decimals)
        widget.setSingleStep(step)
        widget.setValue(value)
        widget.setSuffix(suffix)
        return widget

    def _int_spin(self, minimum: int, maximum: int, value: int, step: int = 1) -> QtWidgets.QSpinBox:
        widget = QtWidgets.QSpinBox()
        widget.setRange(minimum, maximum)
        widget.setSingleStep(step)
        widget.setValue(value)
        return widget

    def _build_settings_panel(self) -> QtWidgets.QWidget:
        panel = QtWidgets.QWidget()
        panel.setObjectName("settingsPanel")
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(7, 7, 7, 12)
        layout.setSpacing(8)

        self.mode_explanation = QtWidgets.QLabel()
        self.mode_explanation.setWordWrap(True)
        self.mode_explanation.setObjectName("warning")
        layout.addWidget(self.mode_explanation)

        basic_group = QtWidgets.QGroupBox("Analysis")
        basic_form = QtWidgets.QFormLayout(basic_group)
        self.min_frequency = self._spin(0, 48_000, 30, decimals=1, suffix=" Hz")
        self.max_frequency = self._spin(20, 96_000, 12_000, decimals=0, step=100, suffix=" Hz")
        self.threshold = self._spin(-160, 0, -80, decimals=1, suffix=" dB")
        self.max_partials = self._int_spin(1, 2048, 64)
        self.min_duration = self._spin(0, 10, 0.10, decimals=3, step=0.01, suffix=" s")
        self.frequency_scale = QtWidgets.QComboBox()
        self.frequency_scale.addItems(["Logarithmic", "Linear"])
        self.show_overlays = QtWidgets.QCheckBox("Show detected overlays")
        self.show_overlays.setChecked(True)
        basic_form.addRow("Minimum frequency", self.min_frequency)
        basic_form.addRow("Maximum frequency", self.max_frequency)
        basic_form.addRow("Amplitude threshold", self.threshold)
        basic_form.addRow("Maximum partials", self.max_partials)
        basic_form.addRow("Minimum duration", self.min_duration)
        basic_form.addRow("Frequency scale", self.frequency_scale)
        basic_form.addRow("", self.show_overlays)
        layout.addWidget(basic_group)

        tuning_group = QtWidgets.QGroupBox("Pitch & tuning")
        tuning_form = QtWidgets.QFormLayout(tuning_group)
        self.reference_frequency = self._spin(300, 500, 440, decimals=3, step=0.1, suffix=" Hz")
        self.pitch_display = QtWidgets.QComboBox()
        self.pitch_display.addItem("12-tone equal temperament", PitchDisplay.TWELVE_TET)
        self.pitch_display.addItem("Quarter-tone approximation", PitchDisplay.QUARTER_TONE)
        self.pitch_display.addItem("Eighth-tone approximation", PitchDisplay.EIGHTH_TONE)
        self.pitch_display.addItem("Custom EDO", PitchDisplay.CUSTOM_EDO)
        self.pitch_display.addItem("Exact frequency", PitchDisplay.EXACT)
        self.custom_edo = self._int_spin(1, 1200, 31)
        self.spelling = QtWidgets.QComboBox()
        self.spelling.addItem("Sharps", PitchSpelling.SHARPS)
        self.spelling.addItem("Flats", PitchSpelling.FLATS)
        self.spelling.addItem("Neutral / numerical", PitchSpelling.NUMERIC)
        tuning_form.addRow("A4 reference", self.reference_frequency)
        tuning_form.addRow("Approximation", self.pitch_display)
        tuning_form.addRow("Custom divisions", self.custom_edo)
        tuning_form.addRow("Spelling", self.spelling)
        layout.addWidget(tuning_group)

        fundamental_group = QtWidgets.QGroupBox("Fundamental interpretation")
        fundamental_form = QtWidgets.QFormLayout(fundamental_group)
        self.fundamental_candidates = QtWidgets.QComboBox()
        self.fundamental_candidates.addItem("Analyze first", None)
        self.manual_fundamental = self._spin(0, 20_000, 0, decimals=4, step=1, suffix=" Hz")
        self.apply_fundamental_button = self._button("Apply without discarding inharmonic peaks", "applyFundamentalButton")
        fundamental_form.addRow("Candidate", self.fundamental_candidates)
        fundamental_form.addRow("Manual override", self.manual_fundamental)
        fundamental_form.addRow(self.apply_fundamental_button)
        layout.addWidget(fundamental_group)

        reduction_group = QtWidgets.QGroupBox("Compositional reduction")
        reduction_form = QtWidgets.QFormLayout(reduction_group)
        self.reduction_rank = QtWidgets.QComboBox()
        self.reduction_rank.addItem("Strongest", "strongest")
        self.reduction_rank.addItem("Most stable", "stability")
        self.reduction_rank.addItem("Lowest first", "lowest")
        self.reduction_max = self._int_spin(1, 128, 12)
        self.reduction_source_min = self._spin(0, 48_000, 20, decimals=1, suffix=" Hz")
        self.reduction_source_max = self._spin(
            20, 96_000, 20_000, decimals=0, step=100, suffix=" Hz"
        )
        self.reduction_threshold = self._spin(-160, 0, -90, decimals=1, suffix=" dB")
        self.reduction_min_stability = self._spin(0, 1, 0, decimals=2, step=0.05)
        self.reduction_duplicate = self._spin(0, 200, 20, decimals=1, suffix=" cents")
        self.reduction_transpose = self._spin(-9_600, 9_600, 0, decimals=1, step=100, suffix=" cents")
        self.reduction_compress = QtWidgets.QCheckBox("Octave-fold into range")
        self.reduction_target_min = self._spin(10, 20_000, 130.81, decimals=2, suffix=" Hz")
        self.reduction_target_max = self._spin(20, 40_000, 1_046.5, decimals=2, suffix=" Hz")
        self.reduction_quantize = QtWidgets.QComboBox()
        self.reduction_quantize.addItem("Preserve exact cents", None)
        self.reduction_quantize.addItem("Semitones (12-EDO)", 12)
        self.reduction_quantize.addItem("Quarter tones (24-EDO)", 24)
        self.reduction_quantize.addItem("Eighth tones (48-EDO)", 48)
        self.reduction_quantize.addItem("Custom EDO", -1)
        self.reduction_custom_edo = self._int_spin(1, 1200, 31)
        self.apply_reduction_button = self._button("Build reduced pitch collection", "applyReductionButton")
        self.clear_reduction_button = self._button("Clear reduction", "clearReductionButton")
        reduction_form.addRow("Rank by", self.reduction_rank)
        reduction_form.addRow("Maximum pitches", self.reduction_max)
        reduction_form.addRow("Source low", self.reduction_source_min)
        reduction_form.addRow("Source high", self.reduction_source_max)
        reduction_form.addRow("Source threshold", self.reduction_threshold)
        reduction_form.addRow("Minimum stability", self.reduction_min_stability)
        reduction_form.addRow("Near-duplicate tolerance", self.reduction_duplicate)
        reduction_form.addRow("Transpose", self.reduction_transpose)
        reduction_form.addRow("", self.reduction_compress)
        reduction_form.addRow("Target low", self.reduction_target_min)
        reduction_form.addRow("Target high", self.reduction_target_max)
        reduction_form.addRow("Quantization", self.reduction_quantize)
        reduction_form.addRow("Custom divisions", self.reduction_custom_edo)
        reduction_form.addRow(self.apply_reduction_button)
        reduction_form.addRow(self.clear_reduction_button)
        layout.addWidget(reduction_group)

        advanced_body = QtWidgets.QWidget()
        advanced_form = QtWidgets.QFormLayout(advanced_body)
        advanced_form.setContentsMargins(6, 6, 6, 6)
        self.window_size = QtWidgets.QComboBox()
        for value in (2048, 4096, 8192, 16384):
            self.window_size.addItem(str(value), value)
        self.hop_size = QtWidgets.QComboBox()
        for value in (128, 256, 512, 1024, 2048, 4096):
            self.hop_size.addItem(str(value), value)
        self.smoothing = self._spin(0, 1, 0.15, decimals=2, step=0.05)
        self.noise_percentile = self._spin(0, 100, 20, decimals=0, suffix=" %")
        self.noise_margin = self._spin(0, 60, 12, decimals=1, suffix=" dB")
        self.prominence = self._spin(0, 60, 6, decimals=1, suffix=" dB")
        self.track_tolerance = self._spin(1, 600, 80, decimals=1, suffix=" cents")
        self.track_gap = self._int_spin(0, 30, 3)
        self.include_transients = QtWidgets.QCheckBox("Retain transient peaks")
        self.include_transients.setChecked(True)
        self.suppress_unstable = QtWidgets.QCheckBox("Suppress short unstable tracks")
        self.mono_min = self._spin(10, 5_000, 50, decimals=1, suffix=" Hz")
        self.mono_max = self._spin(20, 20_000, 2_000, decimals=0, suffix=" Hz")
        self.mono_silence = self._spin(-160, 0, -60, decimals=1, suffix=" dB")
        self.mono_note_duration = self._spin(0.01, 5, 0.08, decimals=3, suffix=" s")
        self.preserve_vibrato = QtWidgets.QCheckBox("Preserve vibrato / glissando")
        self.preserve_vibrato.setChecked(True)
        self.mono_quantize = QtWidgets.QCheckBox("Optional note quantization")
        self.poly_max_notes = self._int_spin(1, 15, 6)
        for label, widget in (
            ("Window size", self.window_size),
            ("Hop size", self.hop_size),
            ("Temporal smoothing", self.smoothing),
            ("Noise percentile", self.noise_percentile),
            ("Above local floor", self.noise_margin),
            ("Peak prominence", self.prominence),
            ("Tracking tolerance", self.track_tolerance),
            ("Allowed track gaps", self.track_gap),
            ("", self.include_transients),
            ("", self.suppress_unstable),
            ("Monophonic low", self.mono_min),
            ("Monophonic high", self.mono_max),
            ("Silence threshold", self.mono_silence),
            ("Minimum note duration", self.mono_note_duration),
            ("", self.preserve_vibrato),
            ("", self.mono_quantize),
            ("Polyphonic note limit", self.poly_max_notes),
        ):
            advanced_form.addRow(label, widget)
        layout.addWidget(CollapsibleSection("Advanced analysis parameters", advanced_body))

        edit_body = QtWidgets.QWidget()
        edit_layout = QtWidgets.QGridLayout(edit_body)
        self.selected_properties = QtWidgets.QLabel("Select a result to inspect or edit it.")
        self.selected_properties.setWordWrap(True)
        self.selected_properties.setObjectName("hint")
        edit_layout.addWidget(self.selected_properties, 0, 0, 1, 3)
        self.hide_button = self._button("Hide / show", "hideTrackButton")
        self.mute_button = self._button("Mute / unmute", "muteTrackButton")
        self.mark_button = self._button("Mark export", "markTrackButton")
        self.merge_button = self._button("Merge tracks", "mergeTracksButton")
        self.split_button = self._button("Split track", "splitTrackButton")
        self.relabel_button = self._button("Relabel", "relabelButton")
        self.correct_frequency_button = self._button("Correct Hz", "correctFrequencyButton")
        self.delete_button = self._button("Delete false detection", "deleteResultButton")
        self.source_region_button = self._button("Hear source region", "sourceRegionButton")
        edit_buttons = (
            self.hide_button,
            self.mute_button,
            self.mark_button,
            self.merge_button,
            self.split_button,
            self.relabel_button,
            self.correct_frequency_button,
            self.delete_button,
            self.source_region_button,
        )
        for index, button in enumerate(edit_buttons):
            edit_layout.addWidget(button, 1 + index // 3, index % 3)
        layout.addWidget(CollapsibleSection("Selected result", edit_body, expanded=True))

        audition_group = QtWidgets.QGroupBox("Audition & resynthesis")
        audition_layout = QtWidgets.QGridLayout(audition_group)
        self.audition_original_button = self._button("Original selection", "auditionOriginalButton")
        self.audition_selected_button = self._button("Selected partials", "auditionSelectedButton")
        self.audition_all_button = self._button("All detected partials", "auditionAllButton")
        self.audition_reduced_button = self._button("Reduced collection", "auditionReducedButton")
        for index, button in enumerate(
            (
                self.audition_original_button,
                self.audition_selected_button,
                self.audition_all_button,
                self.audition_reduced_button,
            )
        ):
            audition_layout.addWidget(button, index // 2, index % 2)
        layout.addWidget(audition_group)

        export_group = QtWidgets.QGroupBox("Export")
        export_layout = QtWidgets.QHBoxLayout(export_group)
        self.export_combo = QtWidgets.QComboBox()
        self.export_combo.setObjectName("exportFormatCombo")
        for label, kind in (
            ("CSV numerical data", "csv"),
            ("Complete JSON", "json"),
            ("Plain-text pitch list", "txt"),
            ("Annotated spectrogram PNG", "png"),
            ("Microtonal MIDI", "midi"),
            ("MusicXML pitch stack", "xml"),
            ("Resynthesized WAV", "wav"),
        ):
            self.export_combo.addItem(label, kind)
        self.export_button = self._button("Export…", "exportButton", primary=True)
        export_layout.addWidget(self.export_combo, 1)
        export_layout.addWidget(self.export_button)
        layout.addWidget(export_group)

        self.analysis_notes = QtWidgets.QLabel("Analysis notes will appear here.")
        self.analysis_notes.setWordWrap(True)
        self.analysis_notes.setObjectName("hint")
        layout.addWidget(self.analysis_notes)
        layout.addStretch(1)
        return panel

    def _wire_signals(self) -> None:
        self.import_action.triggered.connect(self.import_audio_dialog)
        self.open_project_action.triggered.connect(self.open_project_dialog)
        self.save_project_action.triggered.connect(self.save_current_project)
        self.save_project_as_action.triggered.connect(lambda: self.save_current_project(save_as=True))
        self.exit_action.triggered.connect(self.close)
        self.import_button.clicked.connect(self.import_audio_dialog)
        self.open_project_button.clicked.connect(self.open_project_dialog)
        self.analyze_button.clicked.connect(self.start_analysis)
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)

        self.play_button.clicked.connect(self.play_source_selection)
        self.pause_play_button.clicked.connect(self.pause_or_resume_playback)
        self.stop_play_button.clicked.connect(self.stop_playback)
        self.record_button.clicked.connect(self.start_recording)
        self.pause_record_button.clicked.connect(self.pause_recording)
        self.resume_record_button.clicked.connect(self.resume_recording)
        self.stop_record_button.clicked.connect(self.stop_recording)
        self.save_recording_button.clicked.connect(self.save_original_recording)
        self.refresh_devices_button.clicked.connect(self.refresh_input_devices)

        self.audio_display.selectionChanged.connect(self._selection_changed)
        self.audio_display.cursorChanged.connect(self._cursor_changed)
        self.spectrum_panel.viewChanged.connect(self._spectrum_context_changed)
        self.results_table.itemSelectionChanged.connect(self._result_selection_changed)
        self.results_table.itemDoubleClicked.connect(lambda *_: self.play_selected_source_region())
        self.frequency_scale.currentIndexChanged.connect(self._update_frequency_display)
        self.min_frequency.valueChanged.connect(self._update_frequency_display)
        self.max_frequency.valueChanged.connect(self._update_frequency_display)
        self.show_overlays.toggled.connect(self._refresh_overlays)
        self.reference_frequency.valueChanged.connect(self._tuning_controls_changed)
        self.pitch_display.currentIndexChanged.connect(self._tuning_controls_changed)
        self.custom_edo.valueChanged.connect(self._tuning_controls_changed)
        self.spelling.currentIndexChanged.connect(self._tuning_controls_changed)
        self.reduction_quantize.currentIndexChanged.connect(
            self._reduction_quantization_changed
        )
        self.fundamental_candidates.currentIndexChanged.connect(
            self._fundamental_candidate_changed
        )

        self.apply_fundamental_button.clicked.connect(self.apply_selected_fundamental)
        self.apply_reduction_button.clicked.connect(self.apply_reduction)
        self.clear_reduction_button.clicked.connect(self.clear_reduction)
        self.hide_button.clicked.connect(self.toggle_selected_visibility)
        self.mute_button.clicked.connect(self.toggle_selected_mute)
        self.mark_button.clicked.connect(self.toggle_selected_export_mark)
        self.merge_button.clicked.connect(self.merge_selected_tracks)
        self.split_button.clicked.connect(self.split_selected_track)
        self.relabel_button.clicked.connect(self.relabel_selected)
        self.correct_frequency_button.clicked.connect(self.correct_selected_frequency)
        self.delete_button.clicked.connect(self.delete_selected_results)
        self.source_region_button.clicked.connect(self.play_selected_source_region)
        self.audition_original_button.clicked.connect(self.play_source_selection)
        self.audition_selected_button.clicked.connect(self.audition_selected_partials)
        self.audition_all_button.clicked.connect(self.audition_all_partials)
        self.audition_reduced_button.clicked.connect(self.audition_reduced_collection)
        self.export_button.clicked.connect(lambda: self.export_data(self.export_combo.currentData()))

        action_kinds = (
            (self.export_csv_action, "csv"),
            (self.export_json_action, "json"),
            (self.export_text_action, "txt"),
            (self.export_png_action, "png"),
            (self.export_midi_action, "midi"),
            (self.export_xml_action, "xml"),
            (self.export_wav_action, "wav"),
        )
        for action, kind in action_kinds:
            action.triggered.connect(lambda _checked=False, value=kind: self.export_data(value))
        self.about_action.triggered.connect(self.show_about)

    # -------------------------------------------------------------- state sync
    def _set_combo_data(self, combo: QtWidgets.QComboBox, value: Any) -> None:
        index = combo.findData(value)
        if index >= 0:
            combo.setCurrentIndex(index)

    def _sync_controls_from_state(self) -> None:
        self._syncing_controls = True
        self._set_combo_data(self.mode_combo, self.settings.mode)
        self.min_frequency.setValue(self.settings.min_frequency)
        self.max_frequency.setValue(self.settings.max_frequency)
        self.threshold.setValue(self.settings.amplitude_threshold_db)
        self.max_partials.setValue(self.settings.max_partials)
        self.min_duration.setValue(self.settings.minimum_partial_duration)
        self._set_combo_data(self.window_size, self.settings.window_size)
        self._set_combo_data(self.hop_size, self.settings.hop_size)
        self.smoothing.setValue(self.settings.smoothing)
        self.noise_percentile.setValue(self.settings.noise_percentile)
        self.noise_margin.setValue(self.settings.noise_margin_db)
        self.prominence.setValue(self.settings.peak_prominence_db)
        self.track_tolerance.setValue(self.settings.track_frequency_tolerance_cents)
        self.track_gap.setValue(self.settings.track_max_gap_frames)
        self.include_transients.setChecked(self.settings.include_transients)
        self.suppress_unstable.setChecked(self.settings.suppress_unstable)
        self.mono_min.setValue(self.settings.monophonic_min_frequency)
        self.mono_max.setValue(self.settings.monophonic_max_frequency)
        self.mono_silence.setValue(self.settings.monophonic_silence_db)
        self.mono_note_duration.setValue(self.settings.monophonic_min_note_duration)
        self.preserve_vibrato.setChecked(self.settings.monophonic_preserve_vibrato)
        self.mono_quantize.setChecked(self.settings.monophonic_quantize)
        self.poly_max_notes.setValue(self.settings.polyphonic_max_notes)

        self.reference_frequency.setValue(self.tuning.reference_frequency)
        self._set_combo_data(self.pitch_display, self.tuning.display)
        self.custom_edo.setValue(self.tuning.custom_edo)
        self._set_combo_data(self.spelling, self.tuning.spelling)

        self._set_combo_data(self.reduction_rank, self.reduction_settings.rank_by)
        self.reduction_max.setValue(self.reduction_settings.maximum_pitches)
        self.reduction_source_min.setValue(self.reduction_settings.min_frequency)
        self.reduction_source_max.setValue(self.reduction_settings.max_frequency)
        self.reduction_threshold.setValue(self.reduction_settings.amplitude_threshold_db)
        self.reduction_min_stability.setValue(self.reduction_settings.minimum_stability)
        self.reduction_duplicate.setValue(self.reduction_settings.duplicate_tolerance_cents)
        self.reduction_transpose.setValue(self.reduction_settings.transpose_cents)
        self.reduction_compress.setChecked(self.reduction_settings.compress_to_range)
        self.reduction_target_min.setValue(self.reduction_settings.target_min_frequency)
        self.reduction_target_max.setValue(self.reduction_settings.target_max_frequency)
        quantized = self.reduction_settings.quantize_divisions
        if quantized in (None, 12, 24, 48):
            self._set_combo_data(self.reduction_quantize, quantized)
        else:
            self._set_combo_data(self.reduction_quantize, -1)
            self.reduction_custom_edo.setValue(quantized)
        self._syncing_controls = False
        self._pitch_display_changed()
        self._reduction_quantization_changed()
        self._update_frequency_display()

    def _settings_from_controls(self) -> tuple[AnalysisSettings, TuningSettings]:
        settings = AnalysisSettings(
            mode=self.mode_combo.currentData(),
            min_frequency=self.min_frequency.value(),
            max_frequency=self.max_frequency.value(),
            amplitude_threshold_db=self.threshold.value(),
            max_partials=self.max_partials.value(),
            minimum_partial_duration=self.min_duration.value(),
            window_size=int(self.window_size.currentData()),
            hop_size=int(self.hop_size.currentData()),
            smoothing=self.smoothing.value(),
            noise_percentile=self.noise_percentile.value(),
            noise_margin_db=self.noise_margin.value(),
            peak_prominence_db=self.prominence.value(),
            include_transients=self.include_transients.isChecked(),
            suppress_unstable=self.suppress_unstable.isChecked(),
            track_frequency_tolerance_cents=self.track_tolerance.value(),
            track_amplitude_tolerance_db=self.settings.track_amplitude_tolerance_db,
            track_max_gap_frames=self.track_gap.value(),
            f0_min_frequency=self.settings.f0_min_frequency,
            f0_max_frequency=self.settings.f0_max_frequency,
            f0_max_harmonic=self.settings.f0_max_harmonic,
            f0_harmonic_tolerance_cents=self.settings.f0_harmonic_tolerance_cents,
            monophonic_min_frequency=self.mono_min.value(),
            monophonic_max_frequency=self.mono_max.value(),
            monophonic_silence_db=self.mono_silence.value(),
            monophonic_min_note_duration=self.mono_note_duration.value(),
            monophonic_preserve_vibrato=self.preserve_vibrato.isChecked(),
            monophonic_quantize=self.mono_quantize.isChecked(),
            polyphonic_max_notes=self.poly_max_notes.value(),
        )
        tuning = TuningSettings(
            reference_frequency=self.reference_frequency.value(),
            display=self.pitch_display.currentData(),
            custom_edo=self.custom_edo.value(),
            spelling=self.spelling.currentData(),
        )
        if self.audio is not None:
            settings.validate(self.audio.sample_rate)
            if not math.isclose(settings.max_frequency, self.max_frequency.value()):
                self.max_frequency.setValue(settings.max_frequency)
        return settings, tuning

    def _reduction_from_controls(self) -> ReductionSettings:
        quantize = self.reduction_quantize.currentData()
        if quantize == -1:
            quantize = self.reduction_custom_edo.value()
        return ReductionSettings(
            rank_by=self.reduction_rank.currentData(),
            min_frequency=self.reduction_source_min.value(),
            max_frequency=self.reduction_source_max.value(),
            amplitude_threshold_db=self.reduction_threshold.value(),
            minimum_stability=self.reduction_min_stability.value(),
            maximum_pitches=self.reduction_max.value(),
            duplicate_tolerance_cents=self.reduction_duplicate.value(),
            transpose_cents=self.reduction_transpose.value(),
            compress_to_range=self.reduction_compress.isChecked(),
            target_min_frequency=self.reduction_target_min.value(),
            target_max_frequency=self.reduction_target_max.value(),
            quantize_divisions=quantize,
        )

    def _mode_changed(self) -> None:
        self.settings.mode = self.mode_combo.currentData()
        self._update_mode_explanation()

    def _update_mode_explanation(self) -> None:
        mode = self.mode_combo.currentData()
        if mode == AnalysisMode.SPECTRAL:
            text = (
                "Primary mode · cyan peaks are directly measured; amber trajectories are tracked. "
                "An inferred F0 may label credible harmonics but never deletes inharmonic components."
            )
        elif mode == AnalysisMode.MONOPHONIC:
            text = (
                "Separate monophonic mode · preserves a continuous pitch contour before deriving "
                "editable note boundaries. Intended for one dominant voice or instrument."
            )
        else:
            text = (
                "Experimental · violet notes are harmonic-sieve hypotheses, not measured facts. "
                "Confidence and supporting spectral peaks remain visible for manual correction."
            )
        self.mode_explanation.setText(text)

    def _pitch_display_changed(self) -> None:
        custom = self.pitch_display.currentData() == PitchDisplay.CUSTOM_EDO
        self.custom_edo.setEnabled(custom)

    @QtCore.Slot()
    def _reduction_quantization_changed(self) -> None:
        self.reduction_custom_edo.setEnabled(self.reduction_quantize.currentData() == -1)

    @QtCore.Slot()
    def _fundamental_candidate_changed(self) -> None:
        if not self._syncing_controls:
            self.manual_fundamental.setValue(0.0)

    @QtCore.Slot()
    def _tuning_controls_changed(self) -> None:
        self._pitch_display_changed()
        if self._syncing_controls:
            return
        tuning = TuningSettings(
            reference_frequency=self.reference_frequency.value(),
            display=self.pitch_display.currentData(),
            custom_edo=self.custom_edo.value(),
            spelling=self.spelling.currentData(),
        )
        self.tuning = tuning
        self.audio_display.set_tuning(tuning)
        if self.result is None:
            return
        self.result.tuning = replace(tuning)
        for peak in self.result.peaks:
            peak.pitch = describe_frequency(peak.frequency_hz, tuning)
        for track in self.result.tracks:
            track.pitch = describe_frequency(track.average_frequency_hz, tuning)
        for point in self.result.monophonic_contour:
            if point.frequency_hz:
                point.pitch = describe_frequency(point.frequency_hz, tuning)
        for note in self.result.note_events:
            note.pitch = describe_frequency(note.average_frequency_hz, tuning)
        for note in self.result.inferred_notes:
            note.pitch = describe_frequency(note.frequency_hz, tuning)
        for item in self.reduced_pitches:
            item.pitch = describe_frequency(item.transformed_frequency_hz, tuning)
        self._refresh_result_views()
        self.status_label.setText(
            "Pitch labels refreshed from the current tuning; measured frequencies are unchanged"
        )

    def _update_frequency_display(self) -> None:
        logarithmic = self.frequency_scale.currentText().startswith("Log")
        self.audio_display.set_frequency_display(
            self.min_frequency.value(), self.max_frequency.value(), logarithmic
        )

    def _selection_changed(self, start: float, end: float) -> None:
        self.spectrum_panel.set_region(start, end)
        self.status_label.setText(f"Selected {start:.3f}–{end:.3f} s ({end - start:.3f} s)")

    def _cursor_changed(self, time_s: float, frequency: float, amplitude: float, pitch: str) -> None:
        self.cursor_label.setText(
            f"Cursor {time_s:.3f} s · {frequency:.2f} Hz · {pitch} · {amplitude:.1f} dBFS"
        )

    def _update_enabled_state(self) -> None:
        has_audio = self.audio is not None
        has_result = self.result is not None
        has_reduced = bool(self.reduced_pitches)
        recording_state = self.recorder.state if self.recorder else RecorderState.IDLE
        recording = recording_state == RecorderState.RECORDING
        paused = recording_state == RecorderState.PAUSED

        for widget in (self.analyze_button, self.play_button, self.audition_original_button):
            widget.setEnabled(has_audio and not recording and not paused)
        self.record_button.setEnabled(not recording and not paused and self.device_combo.currentData() is not None)
        self.pause_record_button.setEnabled(recording)
        self.resume_record_button.setEnabled(paused)
        self.stop_record_button.setEnabled(recording or paused)
        self.save_recording_button.setEnabled(bool(self.audio and self.audio.recorded))
        self.pause_play_button.setEnabled(has_audio)
        self.stop_play_button.setEnabled(has_audio)
        self.apply_fundamental_button.setEnabled(has_result)
        self.apply_reduction_button.setEnabled(has_result)
        self.clear_reduction_button.setEnabled(has_reduced)
        self.audition_selected_button.setEnabled(has_result)
        self.audition_all_button.setEnabled(has_result)
        self.audition_reduced_button.setEnabled(has_reduced)
        self.export_button.setEnabled(has_result)
        self.save_project_action.setEnabled(has_audio or has_result)
        self.save_project_as_action.setEnabled(has_audio or has_result)
        for action in (
            self.export_csv_action,
            self.export_json_action,
            self.export_text_action,
            self.export_png_action,
            self.export_midi_action,
            self.export_xml_action,
            self.export_wav_action,
        ):
            action.setEnabled(has_result)
        self._result_selection_changed()

    # --------------------------------------------------------------- audio I/O
    @QtCore.Slot()
    def import_audio_dialog(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Import audio",
            "",
            "Audio files (*.wav *.wave *.aif *.aiff *.flac *.mp3 *.m4a *.aac *.ogg *.oga);;All files (*)",
        )
        if path:
            self.load_audio_file(Path(path))

    def load_audio_file(self, path: Path) -> None:
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            audio = import_audio(path)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Could not import audio", str(exc))
            return
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.set_audio(audio)
        self.current_project_path = None
        self.status_label.setText(
            f"Imported {audio.display_name} · {audio.duration:.3f} s · "
            f"{audio.sample_rate:,} Hz · {audio.channels} channel{'s' if audio.channels != 1 else ''}"
        )

    def set_audio(self, audio: AudioData) -> None:
        self.analysis_generation += 1
        self.busy.hide()
        self.stop_playback()
        self.audio = audio
        self.result = None
        self.reduced_pitches = []
        self.current_project_path = None
        self.player.audio = audio
        self.audio_display.clear()
        self.audio_display.set_audio(audio)
        self.audio_display.set_tuning(self.tuning)
        self.spectrum_panel.set_data(None, (0.0, audio.duration))
        self.results_table.populate(None)
        self.pitch_stack.set_results(None)
        self.fundamental_candidates.clear()
        self.fundamental_candidates.addItem("Analyze first", None)
        self.manual_fundamental.setValue(0.0)
        self.analysis_notes.setText(
            "Original audio is preserved. Analysis uses a separate mono float buffer; "
            "channel cancellation is possible when opposite-polarity stereo is downmixed."
        )
        self._update_frequency_display()
        self._update_enabled_state()

    @QtCore.Slot()
    def refresh_input_devices(self) -> None:
        current = self.device_combo.currentData()
        current_index = current.index if isinstance(current, InputDevice) else current
        self.device_combo.clear()
        try:
            devices = list_input_devices()
        except Exception as exc:
            self.device_combo.addItem("No microphone available", None)
            self.device_combo.setToolTip(str(exc))
            self._update_enabled_state()
            return
        if not devices:
            self.device_combo.addItem("No input devices found", None)
        for device in devices:
            label = device.name + (" · default" if device.is_default else "")
            self.device_combo.addItem(label, device)
        if current_index is not None:
            matching = next(
                (
                    index
                    for index in range(self.device_combo.count())
                    if isinstance(self.device_combo.itemData(index), InputDevice)
                    and self.device_combo.itemData(index).index == current_index
                ),
                -1,
            )
            if matching >= 0:
                self.device_combo.setCurrentIndex(matching)
        elif devices:
            default = next(
                (index for index, device in enumerate(devices) if device.is_default), 0
            )
            self.device_combo.setCurrentIndex(default)
        self._update_enabled_state()

    def _update_meter(self, peak: float, clipped: bool) -> None:
        self.level_meter.set_level(peak, clipped)
        self.clip_label.setText("CLIP" if clipped else "")

    @QtCore.Slot()
    def start_recording(self) -> None:
        device = self.device_combo.currentData()
        if not isinstance(device, InputDevice):
            QtWidgets.QMessageBox.warning(self, "No microphone", "Select an available input device first.")
            return
        sample_rate = round(device.default_sample_rate)
        if not 8_000 <= sample_rate <= 384_000:
            sample_rate = 48_000
        self.stop_playback()
        self.recorder = MicrophoneRecorder(
            device=device.index,
            sample_rate=sample_rate,
            channels=1,
            block_size=1024,
            meter_callback=lambda peak, _rms, clipped: self.ui_bridge.meter.emit(peak, clipped),
        )
        try:
            self.recorder.start()
        except Exception as exc:
            self.recorder = None
            QtWidgets.QMessageBox.critical(self, "Recording could not start", str(exc))
            return
        self.status_label.setText(
            f"Recording locally at {sample_rate:,} Hz · offline analysis will run after stop"
        )
        self._update_enabled_state()

    @QtCore.Slot()
    def pause_recording(self) -> None:
        if not self.recorder:
            return
        try:
            self.recorder.pause()
        except AudioError as exc:
            QtWidgets.QMessageBox.warning(self, "Could not pause recording", str(exc))
        self.status_label.setText("Recording paused")
        self._update_enabled_state()

    @QtCore.Slot()
    def resume_recording(self) -> None:
        if not self.recorder:
            return
        try:
            self.recorder.resume()
        except AudioError as exc:
            QtWidgets.QMessageBox.warning(self, "Could not resume recording", str(exc))
        self.status_label.setText("Recording resumed")
        self._update_enabled_state()

    @QtCore.Slot()
    def stop_recording(self) -> None:
        if not self.recorder:
            return
        stop_warning: str | None = None
        try:
            audio = self.recorder.stop(display_name="Microphone recording")
        except Exception as exc:
            audio = self.recorder.result
            if audio is None:
                QtWidgets.QMessageBox.critical(
                    self, "Recording could not stop cleanly", str(exc)
                )
                self._update_enabled_state()
                return
            stop_warning = str(exc)
        self.set_audio(audio)
        self.status_label.setText(
            f"Recording preserved in memory ({audio.duration:.2f} s). Save the original or save a project."
        )
        self._update_meter(0.0, False)
        if stop_warning:
            QtWidgets.QMessageBox.warning(
                self,
                "Recording recovered",
                stop_warning + "\n\nThe captured audio was recovered and remains available to save.",
            )
        if self.analyze_after_record.isChecked():
            QtCore.QTimer.singleShot(0, self.start_analysis)

    @QtCore.Slot()
    def save_original_recording(self) -> None:
        if not self.audio or not self.audio.recorded:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save original recording", "recording.wav", "WAV audio (*.wav)"
        )
        if not path:
            return
        try:
            self.last_recording_path = save_wav(self.audio, path, subtype="FLOAT")
            self.audio.source_path = self.last_recording_path
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Could not save recording", str(exc))
            return
        self.status_label.setText(f"Original recording saved to {self.last_recording_path}")

    # -------------------------------------------------------------- playback
    def _playback_finished_from_thread(self) -> None:
        self.ui_bridge.playbackFinished.emit()

    @QtCore.Slot()
    def _playback_finished(self) -> None:
        self.playhead_wave.hide()
        self.playhead_spec.hide()
        self.status_label.setText("Playback finished")

    @QtCore.Slot()
    def play_source_selection(self) -> None:
        if self.audio is None:
            return
        start, end = self.audio_display.selection()
        if end - start <= 1.0 / self.audio.sample_rate:
            start, end = 0.0, self.audio.duration
        try:
            self.player.play(self.audio, start_time=start, end_time=end, loop=self.loop_checkbox.isChecked())
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Playback unavailable", str(exc))
            return
        self.status_label.setText(
            f"Playing source {start:.3f}–{end:.3f} s" + (" · loop" if self.loop_checkbox.isChecked() else "")
        )

    @QtCore.Slot()
    def pause_or_resume_playback(self) -> None:
        try:
            if self.player.state == PlaybackState.PLAYING:
                self.player.pause()
                self.pause_play_button.setText("Resume")
                self.status_label.setText("Playback paused")
            elif self.player.state == PlaybackState.PAUSED:
                self.player.resume()
                self.pause_play_button.setText("Pause")
                self.status_label.setText("Playback resumed")
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Playback error", str(exc))

    @QtCore.Slot()
    def stop_playback(self) -> None:
        with suppress(Exception):
            self.player.stop()
        if hasattr(self, "pause_play_button"):
            self.pause_play_button.setText("Pause")
        if hasattr(self, "playhead_wave"):
            self.playhead_wave.hide()
            self.playhead_spec.hide()

    def _update_playhead(self) -> None:
        if self.player.state in (PlaybackState.PLAYING, PlaybackState.PAUSED):
            position = self.player.position_seconds
            self.playhead_wave.setPos(position)
            self.playhead_spec.setPos(position)
            self.playhead_wave.show()
            self.playhead_spec.show()

    def _play_synthesized(self, samples: np.ndarray, sample_rate: int, label: str) -> None:
        if samples.size == 0:
            QtWidgets.QMessageBox.information(self, "Nothing to audition", "No audible partials are available.")
            return
        audition = AudioData(
            samples=np.asarray(samples, dtype=np.float32),
            sample_rate=sample_rate,
            display_name=label,
            metadata={"generated": "additive audition"},
        )
        try:
            self.player.play(audition, start_time=0, end_time=audition.duration, loop=False)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Audition unavailable", str(exc))
            return
        self.status_label.setText(f"Auditioning {label} · sine resynthesis is not phase-accurate reconstruction")

    @QtCore.Slot()
    def audition_selected_partials(self) -> None:
        if not self.result or not self.audio:
            return
        selected = self.results_table.selected_objects()
        tracks = [item for item in selected if isinstance(item, PartialTrack)]
        events = [item for item in selected if isinstance(item, NoteEvent)]
        static = [
            item
            for item in selected
            if isinstance(item, (SpectralPeak, ReducedPitch, InferredNote))
        ]
        if tracks:
            start = min(track.start_time for track in tracks)
            end = max(track.end_time for track in tracks)
            samples = synthesize_tracks(tracks, self.audio.sample_rate, start_time=start, end_time=max(end, start + 0.05))
            self._play_synthesized(samples, self.audio.sample_rate, "selected partial tracks")
        elif events:
            start = min(note.start_time for note in events)
            end = max(note.end_time for note in events)
            samples = synthesize_note_events(
                events,
                self.audio.sample_rate,
                start_time=start,
                end_time=end,
            )
            self._play_synthesized(samples, self.audio.sample_rate, "selected note events")
        elif static:
            samples = synthesize_peaks(static, 1.2, self.audio.sample_rate)
            self._play_synthesized(samples, self.audio.sample_rate, "selected spectral components")
        else:
            QtWidgets.QMessageBox.information(
                self,
                "Select results",
                "Select measured peaks, tracked partials, or inferred notes in the table.",
            )

    @QtCore.Slot()
    def audition_all_partials(self) -> None:
        if not self.result or not self.audio:
            return
        tracks = [track for track in self.result.tracks if track.visible and not track.muted]
        if tracks:
            start, end = self.audio_display.selection()
            samples = synthesize_tracks(tracks, self.audio.sample_rate, start_time=start, end_time=end)
        elif self.result.note_events:
            start, end = self.audio_display.selection()
            samples = synthesize_note_events(
                self.result.note_events,
                self.audio.sample_rate,
                start_time=start,
                end_time=end,
            )
        elif self.result.inferred_notes:
            notes = [
                note
                for note in self.result.inferred_notes
                if note.visible and not note.muted
            ]
            samples = synthesize_peaks(notes, 1.2, self.audio.sample_rate)
        else:
            peaks = [peak for peak in self.result.peaks if peak.visible and not peak.muted]
            if len(peaks) > self.settings.max_partials:
                peaks = sorted(peaks, key=lambda peak: peak.amplitude_db, reverse=True)[: self.settings.max_partials]
            samples = synthesize_peaks(peaks, 1.2, self.audio.sample_rate)
        self._play_synthesized(samples, self.audio.sample_rate, "detected spectrum")

    @QtCore.Slot()
    def audition_reduced_collection(self) -> None:
        if not self.reduced_pitches or not self.audio:
            return
        samples = synthesize_peaks(self.reduced_pitches, 1.5, self.audio.sample_rate)
        self._play_synthesized(samples, self.audio.sample_rate, "reduced pitch collection")

    # --------------------------------------------------------------- analysis
    @QtCore.Slot()
    def start_analysis(self) -> None:
        if self.audio is None:
            QtWidgets.QMessageBox.information(self, "No audio", "Import or record audio first.")
            return
        try:
            settings, tuning = self._settings_from_controls()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid analysis settings", str(exc))
            return
        start, end = self.audio_display.selection()
        if end <= start:
            start, end = 0.0, self.audio.duration
        self.settings, self.tuning = settings, tuning
        self.audio_display.set_tuning(tuning)
        self.analysis_generation += 1
        generation = self.analysis_generation
        task = AnalysisTask(generation, self.audio, replace(settings), replace(tuning), start, end)
        task.signals.finished.connect(self._analysis_finished)
        task.signals.failed.connect(self._analysis_failed)
        task.signals.finished.connect(lambda _generation, _result, current=task: self.analysis_tasks.discard(current))
        task.signals.failed.connect(lambda _generation, _error, _trace, current=task: self.analysis_tasks.discard(current))
        self.analysis_tasks.add(task)
        self.analyze_button.setEnabled(False)
        self.busy.show()
        self.status_label.setText(
            f"Analyzing {start:.3f}–{end:.3f} s offline · {self.mode_combo.currentText()}"
        )
        self.thread_pool.start(task)

    @QtCore.Slot(int, object)
    def _analysis_finished(self, generation: int, result: AnalysisResult) -> None:
        if generation != self.analysis_generation:
            return
        self.busy.hide()
        self.result = result
        self.reduced_pitches = []
        self.settings = result.settings
        self.tuning = result.tuning
        self._show_result()
        if result.settings.mode == AnalysisMode.SPECTRAL:
            summary = f"{len(result.peaks):,} measured peaks · {len(result.tracks):,} partial tracks"
        elif result.settings.mode == AnalysisMode.MONOPHONIC:
            voiced = sum(point.voiced for point in result.monophonic_contour)
            summary = f"{voiced:,} voiced frames · {len(result.note_events):,} derived note events"
        else:
            summary = f"{len(result.peaks):,} measured peaks · {len(result.inferred_notes):,} inferred note hypotheses"
        self.status_label.setText(f"Analysis complete · {summary}")
        self._update_enabled_state()

    @QtCore.Slot(int, str, str)
    def _analysis_failed(self, generation: int, message: str, details: str) -> None:
        if generation != self.analysis_generation:
            return
        self.busy.hide()
        self._update_enabled_state()
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Icon.Critical, "Analysis failed", message, parent=self)
        box.setDetailedText(details)
        box.exec()

    def _show_result(self) -> None:
        if self.result is None:
            return
        self.audio_display.set_tuning(self.result.tuning)
        self.audio_display.set_spectrogram(self.result.spectrogram)
        self.spectrum_panel.set_data(self.result.spectrogram, self.audio_display.selection())
        self._populate_fundamental_candidates()
        self.analysis_notes.setText("\n".join(f"• {note}" for note in self.result.analysis_notes))
        self._refresh_result_views()

    def _refresh_result_views(self) -> None:
        self._spectrum_context_changed()
        self.pitch_stack.set_results(self.result, self.reduced_pitches)
        self._refresh_overlays()
        self._result_selection_changed()

    @QtCore.Slot()
    def _spectrum_context_changed(self) -> None:
        """Drive the result table from the frozen frame or averaged time range."""

        if self.result is None:
            self.results_table.populate_items([])
            return
        items: list[Any] = []
        if self.spectrum_panel.frame_mode and self.result.spectrogram is not None:
            frame_index = self.spectrum_panel.frame_slider.value()
            frame_time = float(self.result.spectrogram.times[frame_index])
            items.extend(
                sorted(
                    (
                        peak
                        for peak in self.result.peaks
                        if peak.frame_index == frame_index
                    ),
                    key=lambda item: item.amplitude_db,
                    reverse=True,
                )[: self.result.settings.max_partials]
            )
            items.extend(
                note
                for note in self.result.note_events
                if note.start_time <= frame_time <= note.end_time
            )
            items.extend(self.result.inferred_notes)
        else:
            start, end = sorted(self.spectrum_panel.region)
            if self.result.tracks:
                items.extend(
                    sorted(
                        (
                            track
                            for track in self.result.tracks
                            if track.end_time >= start and track.start_time <= end
                        ),
                        key=lambda item: item.average_amplitude_db,
                        reverse=True,
                    )
                )
            if self.result.peaks:
                items.extend(
                    sorted(
                        (
                            peak
                            for peak in self.result.peaks
                            if start <= peak.time_s <= end
                        ),
                        key=lambda item: item.amplitude_db,
                        reverse=True,
                    )[:500]
                )
            items.extend(
                note
                for note in self.result.note_events
                if note.end_time >= start and note.start_time <= end
            )
            items.extend(self.result.inferred_notes)
        items.extend(self.reduced_pitches)
        self.results_table.populate_items(items)

    def _refresh_overlays(self) -> None:
        self.audio_display.set_overlays(
            self.result,
            show=self.show_overlays.isChecked(),
            selected_ids=self.results_table.selected_ids(),
        )

    def _populate_fundamental_candidates(self) -> None:
        with QtCore.QSignalBlocker(self.fundamental_candidates):
            self.fundamental_candidates.clear()
            self.manual_fundamental.setValue(0.0)
            if not self.result or not self.result.fundamental_candidates:
                self.fundamental_candidates.addItem("No credible candidate", None)
                return
            selected_index = 0
            for index, candidate in enumerate(self.result.fundamental_candidates, start=1):
                self.fundamental_candidates.addItem(
                    f"{index}. {candidate.frequency_hz:.4f} Hz · confidence {candidate.confidence:.2f} · "
                    f"{candidate.supporting_harmonics} supports",
                    candidate.frequency_hz,
                )
                if self.result.selected_fundamental_hz and math.isclose(
                    candidate.frequency_hz,
                    self.result.selected_fundamental_hz,
                    rel_tol=1.0e-6,
                ):
                    selected_index = index - 1
            self.fundamental_candidates.setCurrentIndex(selected_index)
            if self.result.selected_fundamental_hz and not math.isclose(
                float(self.fundamental_candidates.currentData()),
                self.result.selected_fundamental_hz,
                rel_tol=1.0e-6,
            ):
                self.manual_fundamental.setValue(self.result.selected_fundamental_hz)

    @QtCore.Slot()
    def apply_selected_fundamental(self) -> None:
        if not self.result:
            return
        manual = self.manual_fundamental.value()
        selected = manual if manual > 0 else self.fundamental_candidates.currentData()
        apply_harmonic_interpretation(self.result, selected)
        basis = f"{selected:.4f} Hz" if selected else "none"
        self.status_label.setText(f"Harmonic interpretation updated · F0 {basis}; inharmonic results retained")
        self._refresh_result_views()

    # --------------------------------------------------------------- reduction
    @QtCore.Slot()
    def apply_reduction(self) -> None:
        if not self.result:
            return
        try:
            _settings, self.tuning = self._settings_from_controls()
            self.reduction_settings = self._reduction_from_controls()
            sources: list[Any] = list(self.result.tracks or self.result.peaks)
            if not sources:
                QtWidgets.QMessageBox.information(
                    self,
                    "No spectral collection",
                    "Compositional reduction uses measured spectral peaks or tracked partials. "
                    "Run spectral-partial mode for this operation.",
                )
                return
            self.reduced_pitches = reduce_spectrum(sources, self.reduction_settings, self.tuning)
        except (ValueError, TypeError) as exc:
            QtWidgets.QMessageBox.warning(self, "Could not reduce spectrum", str(exc))
            return
        self._refresh_result_views()
        self.result_tabs.setCurrentWidget(self.pitch_stack)
        self.status_label.setText(
            f"Reduced spectrum to {len(self.reduced_pitches)} pitches · original frequencies and operations retained"
        )
        self._update_enabled_state()

    @QtCore.Slot()
    def clear_reduction(self) -> None:
        self.reduced_pitches = []
        self._refresh_result_views()
        self.status_label.setText("Reduction cleared; measured and tracked data unchanged")
        self._update_enabled_state()

    # --------------------------------------------------------------- editing
    def _result_selection_changed(self) -> None:
        selected = self.results_table.selected_objects() if hasattr(self, "results_table") else []
        tracks = [item for item in selected if isinstance(item, PartialTrack)]
        has_selected = bool(selected)
        for button in (
            self.hide_button,
            self.mute_button,
            self.mark_button,
            self.relabel_button,
            self.correct_frequency_button,
            self.delete_button,
            self.source_region_button,
        ):
            button.setEnabled(has_selected)
        self.merge_button.setEnabled(len(tracks) >= 2)
        self.split_button.setEnabled(len(selected) == 1 and isinstance(selected[0], PartialTrack))
        if not selected:
            self.selected_properties.setText("Select a result to inspect or edit it.")
        else:
            item = selected[0]
            frequency = getattr(item, "average_frequency_hz", None) or getattr(item, "frequency_hz", None)
            confidence = getattr(item, "confidence", None)
            kind = getattr(item, "kind", type(item).__name__)
            text = f"{kind}"
            if frequency:
                text += f" · {frequency:.5f} Hz"
            if confidence is not None:
                text += f" · confidence {confidence:.3f}"
            if len(selected) > 1:
                text += f" · {len(selected)} selected"
            self.selected_properties.setText(text)
        self._refresh_overlays()

    def _selected_mutable(self) -> list[Any]:
        return [
            item
            for item in self.results_table.selected_objects()
            if isinstance(item, (PartialTrack, SpectralPeak, InferredNote, ReducedPitch, NoteEvent))
        ]

    @QtCore.Slot()
    def toggle_selected_visibility(self) -> None:
        for item in self._selected_mutable():
            if hasattr(item, "visible"):
                item.visible = not item.visible
        self._refresh_result_views()

    @QtCore.Slot()
    def toggle_selected_mute(self) -> None:
        for item in self._selected_mutable():
            if hasattr(item, "muted"):
                item.muted = not item.muted
        self._refresh_result_views()

    @QtCore.Slot()
    def toggle_selected_export_mark(self) -> None:
        for item in self._selected_mutable():
            if hasattr(item, "marked_for_export"):
                item.marked_for_export = not item.marked_for_export
        self._refresh_result_views()

    def _summarize_edited_track(self, track: PartialTrack) -> None:
        if not track.points:
            return
        frequencies = np.asarray([point.frequency_hz for point in track.points])
        amplitudes = np.asarray([point.amplitude_db for point in track.points])
        weights = np.maximum(10 ** (amplitudes / 20), 1e-12)
        track.average_frequency_hz = float(np.sum(frequencies * weights) / np.sum(weights))
        track.average_amplitude_db = float(np.mean(amplitudes))
        steps = np.diff([point.time_s for point in track.points])
        hop = float(np.median(steps[steps > 0])) if np.any(steps > 0) else 0.0
        track.duration_s = max(hop, track.end_time - track.start_time + hop)
        cents = 1200 * np.log2(np.maximum(frequencies, 1e-12) / track.average_frequency_hz)
        mad = float(np.median(np.abs(cents - np.median(cents))))
        track.frequency_stability = float(math.exp(-mad / 35.0))
        track.confidence = float(np.mean([point.confidence for point in track.points]))
        track.pitch = describe_frequency(track.average_frequency_hz, self.tuning)
        track.user_edited = True

    @QtCore.Slot()
    def merge_selected_tracks(self) -> None:
        if not self.result:
            return
        tracks = [item for item in self.results_table.selected_objects() if isinstance(item, PartialTrack)]
        if len(tracks) < 2:
            return
        points = [point for track in tracks for point in track.points]
        frame_indices = [point.frame_index for point in points]
        if len(frame_indices) != len(set(frame_indices)):
            QtWidgets.QMessageBox.information(
                self,
                "Cannot merge overlapping tracks",
                "The selected tracks contain competing measurements in the same frame. "
                "Split them into non-overlapping segments before merging so no source point is lost.",
            )
            return
        merged = PartialTrack(
            points=sorted(points, key=lambda point: (point.time_s, point.frequency_hz))
        )
        merged.label_override = next((track.label_override for track in tracks if track.label_override), None)
        self._summarize_edited_track(merged)
        source_track_ids = {track.id for track in tracks}
        for peak in self.result.peaks:
            if peak.track_id in source_track_ids:
                peak.track_id = merged.id
        self.result.tracks = [track for track in self.result.tracks if track not in tracks]
        self.result.tracks.append(merged)
        self.status_label.setText(f"Merged {len(tracks)} partial tracks; source peak measurements retained")
        self._refresh_result_views()

    @QtCore.Slot()
    def split_selected_track(self) -> None:
        if not self.result:
            return
        current = self.results_table.current_object()
        if not isinstance(current, PartialTrack) or len(current.points) < 2:
            return
        default = sum(self.audio_display.selection()) / 2.0
        split_time, accepted = QtWidgets.QInputDialog.getDouble(
            self,
            "Split partial track",
            "Split at time (seconds)",
            min(max(default, current.start_time), current.end_time),
            current.start_time,
            current.end_time,
            4,
        )
        if not accepted:
            return
        before = [point for point in current.points if point.time_s <= split_time]
        after = [point for point in current.points if point.time_s > split_time]
        if not before or not after:
            QtWidgets.QMessageBox.information(self, "Cannot split here", "Choose a time between two detected points.")
            return
        replacements = [PartialTrack(points=before), PartialTrack(points=after)]
        for track in replacements:
            track.label_override = current.label_override
            self._summarize_edited_track(track)
        replacement_for_peak = {
            point.peak_id: track.id
            for track in replacements
            for point in track.points
            if point.peak_id
        }
        for peak in self.result.peaks:
            if peak.track_id == current.id:
                peak.track_id = replacement_for_peak.get(peak.id)
        self.result.tracks = [track for track in self.result.tracks if track is not current] + replacements
        self.status_label.setText(f"Split partial track at {split_time:.4f} s")
        self._refresh_result_views()

    @QtCore.Slot()
    def relabel_selected(self) -> None:
        selected = self._selected_mutable()
        if not selected:
            return
        current = getattr(selected[0], "label_override", "") or ""
        label, accepted = QtWidgets.QInputDialog.getText(self, "Change pitch label", "Label", text=current)
        if not accepted:
            return
        for item in selected:
            if hasattr(item, "label_override"):
                item.label_override = label or None
            if hasattr(item, "user_edited"):
                item.user_edited = True
        self._refresh_result_views()

    @QtCore.Slot()
    def correct_selected_frequency(self) -> None:
        selected = self._selected_mutable()
        if len(selected) != 1:
            return
        item = selected[0]
        current = getattr(item, "average_frequency_hz", None) or getattr(item, "frequency_hz", None)
        if current is None and isinstance(item, ReducedPitch):
            current = item.transformed_frequency_hz
        if not current:
            return
        value, accepted = QtWidgets.QInputDialog.getDouble(
            self, "Correct inferred / edited frequency", "Frequency (Hz)", current, 0.001, 100_000, 6
        )
        if not accepted:
            return
        if isinstance(item, PartialTrack):
            ratio = value / item.average_frequency_hz
            for point in item.points:
                point.frequency_hz *= ratio
            self._summarize_edited_track(item)
        elif isinstance(item, ReducedPitch):
            item.transformed_frequency_hz = value
            item.operations.append(f"manual correction to {value:.9g} Hz")
            item.pitch = describe_frequency(value, self.tuning)
        elif isinstance(item, NoteEvent):
            item.average_frequency_hz = value
            item.pitch = describe_frequency(value, self.tuning)
            item.user_edited = True
        else:
            item.frequency_hz = value
            item.pitch = describe_frequency(value, self.tuning)
            if hasattr(item, "user_edited"):
                item.user_edited = True
        self.status_label.setText("Manual frequency correction applied; export will retain the edited result state")
        self._refresh_result_views()

    @QtCore.Slot()
    def delete_selected_results(self) -> None:
        if not self.result:
            return
        selected_objects = self.results_table.selected_objects()
        selected = {id(item) for item in selected_objects}
        if not selected_objects:
            return
        deleted_track_ids = {
            item.id for item in selected_objects if isinstance(item, PartialTrack)
        }
        deleted_peak_ids = {
            item.id for item in selected_objects if isinstance(item, SpectralPeak)
        }
        for peak in self.result.peaks:
            if peak.track_id in deleted_track_ids:
                peak.track_id = None
        surviving_tracks: list[PartialTrack] = []
        for track in self.result.tracks:
            if id(track) in selected:
                continue
            if deleted_peak_ids:
                remaining = [
                    point for point in track.points if point.peak_id not in deleted_peak_ids
                ]
                if len(remaining) != len(track.points):
                    track.points = remaining
                    if track.points:
                        self._summarize_edited_track(track)
            if track.points:
                surviving_tracks.append(track)
        self.result.tracks = surviving_tracks
        self.result.peaks = [item for item in self.result.peaks if id(item) not in selected]
        self.result.inferred_notes = [item for item in self.result.inferred_notes if id(item) not in selected]
        self.result.note_events = [item for item in self.result.note_events if id(item) not in selected]
        self.reduced_pitches = [item for item in self.reduced_pitches if id(item) not in selected]
        self.status_label.setText("Selected false detections deleted from this project; source audio unchanged")
        self._refresh_result_views()

    @QtCore.Slot()
    def play_selected_source_region(self) -> None:
        if not self.audio:
            return
        selected = self.results_table.selected_objects()
        if selected:
            item = selected[0]
            if isinstance(item, PartialTrack):
                start, end = item.start_time, max(item.end_time, item.start_time + 0.05)
            elif isinstance(item, NoteEvent):
                start, end = item.start_time, item.end_time
            else:
                time_s = getattr(item, "time_s", sum(self.audio_display.selection()) / 2)
                start, end = max(0, time_s - 0.1), min(self.audio.duration, time_s + 0.1)
            self.audio_display.set_selection(start, end)
        self.play_source_selection()

    # --------------------------------------------------------------- projects
    @QtCore.Slot()
    def open_project_dialog(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open Spectral Workbench project", "", "Spectral Workbench (*.swork)"
        )
        if path:
            self.open_project(Path(path))

    def open_project(self, path: Path) -> None:
        self.analysis_generation += 1
        self.busy.hide()
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            project = load_project(path)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Could not open project", str(exc))
            return
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.current_project_path = path.resolve()
        self.settings = project.settings
        self.tuning = project.tuning
        self.reduction_settings = project.reduction_settings
        self.reduced_pitches = project.reductions
        self.result = project.result
        self._sync_controls_from_state()
        last_format = project.export_settings.get("last_format")
        if last_format:
            self._set_combo_data(self.export_combo, last_format)
        if project.audio is not None:
            self.stop_playback()
            self.audio = project.audio
            self.player.audio = project.audio
            self.audio_display.clear()
            self.audio_display.set_audio(project.audio)
            self.audio_display.set_tuning(self.tuning)
            if project.selected_ranges:
                self.audio_display.set_selection(*project.selected_ranges[0])
        else:
            self.audio = None
            self.player.audio = None
            self.audio_display.clear()
            if self.result:
                selection = (
                    project.selected_ranges[0]
                    if project.selected_ranges
                    else (self.result.region_start, self.result.region_end)
                )
                self.audio_display.set_time_bounds(0.0, self.result.region_end)
                self.audio_display.set_selection(*selection)
        if self.result:
            self._show_result()
        else:
            self.results_table.populate(None)
            self.pitch_stack.set_results(None)
        self.status_label.setText(f"Opened project {path.name}")
        self._update_enabled_state()
        for warning in project.warnings:
            if warning.code == "missing-source":
                answer = QtWidgets.QMessageBox.warning(
                    self,
                    "Source audio moved or deleted",
                    warning.message + "\n\nRelink it now?",
                    QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
                )
                if answer == QtWidgets.QMessageBox.StandardButton.Yes:
                    self.relink_project_source(project)
            else:
                QtWidgets.QMessageBox.warning(self, "Project warning", warning.message)

    def relink_project_source(self, project: ProjectData | None = None) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Relink source audio",
            "",
            "Audio files (*.wav *.aif *.aiff *.flac *.mp3 *.m4a *.ogg *.oga);;All files (*)",
        )
        if not path:
            return
        if project is None:
            project = self._project_data()
        try:
            audio = relink_source(project, path)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Could not relink source", str(exc))
            return
        selection = self.audio_display.selection()
        self.audio = audio
        self.player.audio = audio
        self.audio_display.set_audio(audio)
        self.audio_display.set_selection(
            min(selection[0], audio.duration), min(selection[1], audio.duration)
        )
        if self.result:
            self.audio_display.set_spectrogram(self.result.spectrogram)
            self._refresh_overlays()
        self.status_label.setText(f"Relinked source to {path}")
        self._update_enabled_state()

    def _project_data(self) -> ProjectData:
        try:
            self.settings, self.tuning = self._settings_from_controls()
            self.reduction_settings = self._reduction_from_controls()
        except ValueError:
            pass
        return ProjectData(
            audio=self.audio,
            settings=self.settings,
            tuning=self.tuning,
            result=self.result,
            selected_ranges=[self.audio_display.selection()]
            if self.audio or self.result
            else [],
            reduction_settings=self.reduction_settings,
            reductions=self.reduced_pitches,
            manual_edits={
                "selected_fundamental_hz": self.result.selected_fundamental_hz if self.result else None,
                "edited_track_ids": [track.id for track in self.result.tracks if track.user_edited] if self.result else [],
            },
            export_settings={"last_format": self.export_combo.currentData()},
            metadata={"application": "Spectral Workbench", "version": "0.1.0"},
        )

    @QtCore.Slot()
    def save_current_project(self, save_as: bool = False) -> None:
        if save_as or self.current_project_path is None:
            default = str(self.current_project_path or Path("analysis.swork"))
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Save Spectral Workbench project", default, "Spectral Workbench (*.swork)"
            )
            if not path:
                return
            destination = Path(path)
        else:
            destination = self.current_project_path
        try:
            saved = save_project(destination, self._project_data())
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Could not save project", str(exc))
            return
        self.current_project_path = saved
        self.status_label.setText(f"Project saved to {saved}")

    # ---------------------------------------------------------------- exports
    def _export_provenance(self) -> dict[str, Any]:
        return {
            "source_path": str(self.audio.source_path) if self.audio and self.audio.source_path else None,
            "source_name": self.audio.display_name if self.audio else None,
            "recorded": self.audio.recorded if self.audio else False,
            "project_path": str(self.current_project_path) if self.current_project_path else None,
        }

    @QtCore.Slot(str)
    def export_data(self, kind: str) -> None:
        if not self.result:
            return
        filters = {
            "csv": ("CSV data", "CSV (*.csv)", ".csv"),
            "json": ("Complete JSON", "JSON (*.json)", ".json"),
            "txt": ("Pitch list", "Text (*.txt)", ".txt"),
            "png": ("Annotated spectrogram", "PNG image (*.png)", ".png"),
            "midi": ("Microtonal MIDI", "MIDI (*.mid)", ".mid"),
            "xml": ("MusicXML pitch stack", "MusicXML (*.musicxml *.xml)", ".musicxml"),
            "wav": ("Resynthesized spectrum", "WAV audio (*.wav)", ".wav"),
        }
        title, file_filter, suffix = filters[kind]
        base = Path(self.audio.display_name).stem if self.audio else "analysis"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, f"Export {title}", f"{base}_{kind}{suffix}", file_filter
        )
        if not path:
            return
        destination = Path(path)
        payload: Any = self.reduced_pitches if self.reduced_pitches and kind in {"txt", "midi", "xml"} else self.result
        try:
            if kind == "csv":
                written = export_csv(
                    destination,
                    self.result,
                    reduced_pitches=self.reduced_pitches,
                    provenance=self._export_provenance(),
                    export_settings={"marked_only": False},
                )
            elif kind == "json":
                written = export_json(
                    destination,
                    self.result,
                    reduced_pitches=self.reduced_pitches,
                    provenance=self._export_provenance(),
                    export_settings={"complete": True},
                )
            elif kind == "txt":
                written = export_pitch_list(destination, payload, tuning=self.tuning)
            elif kind == "png":
                from pyqtgraph.exporters import ImageExporter

                exporter = ImageExporter(self.audio_display.spectrogram_plot.plotItem)
                exporter.parameters()["width"] = 1800
                exporter.export(str(destination))
                written = destination
            elif kind == "midi":
                warnings = export_midi(destination, payload, tuning=self.tuning)
                written = destination
                if warnings:
                    QtWidgets.QMessageBox.warning(self, "MIDI approximation", "\n\n".join(warnings))
            elif kind == "xml":
                written = export_musicxml(destination, payload, tuning=self.tuning)
            else:
                sample_rate = self.audio.sample_rate if self.audio else 48_000
                selected = self.results_table.selected_objects()
                selected_tracks = [item for item in selected if isinstance(item, PartialTrack)]
                selected_events = [item for item in selected if isinstance(item, NoteEvent)]
                selected_static = [
                    item
                    for item in selected
                    if isinstance(item, (SpectralPeak, ReducedPitch, InferredNote))
                ]
                if selected_tracks:
                    start = min(track.start_time for track in selected_tracks)
                    end = max(track.end_time for track in selected_tracks)
                    samples = synthesize_tracks(selected_tracks, sample_rate, start_time=start, end_time=max(end, start + 0.05))
                elif selected_events:
                    start = min(note.start_time for note in selected_events)
                    end = max(note.end_time for note in selected_events)
                    samples = synthesize_note_events(
                        selected_events,
                        sample_rate,
                        start_time=start,
                        end_time=end,
                    )
                elif selected_static:
                    samples = synthesize_peaks(selected_static, 2.0, sample_rate)
                elif self.reduced_pitches:
                    samples = synthesize_peaks(self.reduced_pitches, 2.0, sample_rate)
                elif self.result.note_events:
                    samples = synthesize_note_events(
                        self.result.note_events,
                        sample_rate,
                        start_time=self.result.region_start,
                        end_time=self.result.region_end,
                        marked_only=True,
                    )
                elif self.result.tracks:
                    samples = synthesize_tracks(
                        self.result.tracks,
                        sample_rate,
                        start_time=self.result.region_start,
                        end_time=self.result.region_end,
                        marked_only=True,
                    )
                elif self.result.inferred_notes:
                    samples = synthesize_peaks(
                        [
                            note
                            for note in self.result.inferred_notes
                            if note.marked_for_export and note.visible and not note.muted
                        ],
                        2.0,
                        sample_rate,
                    )
                else:
                    samples = synthesize_peaks(
                        [
                            peak
                            for peak in self.result.peaks
                            if peak.marked_for_export and peak.visible and not peak.muted
                        ],
                        2.0,
                        sample_rate,
                    )
                written = export_wav(destination, samples, sample_rate)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, f"Could not export {title}", str(exc))
            return
        self.status_label.setText(f"Exported {title} to {written}")

    # ----------------------------------------------------------------- misc
    @QtCore.Slot()
    def show_about(self) -> None:
        QtWidgets.QMessageBox.about(
            self,
            "About Spectral Workbench",
            "<h2>Spectral Workbench 0.1.0</h2>"
            "<p>A local, offline analysis and compositional reduction tool.</p>"
            "<p><span style='color:#58c7d8'>Cyan</span> = measured peaks; "
            "<span style='color:#e2b65c'>amber</span> = tracked partials; "
            "<span style='color:#bd8af3'>violet</span> = inferred fundamentals or notes.</p>"
            "<p>Exact frequency measurements remain separate from every notation approximation. "
            "Audio is never uploaded.</p>",
        )

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self.recorder and self.recorder.state in (RecorderState.RECORDING, RecorderState.PAUSED):
            answer = QtWidgets.QMessageBox.question(
                self,
                "Recording in progress",
                "Stop and discard this unsaved recording, then close?",
                QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.Cancel,
            )
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            with suppress(Exception):
                self.recorder.stop()
        self.analysis_generation += 1
        self.stop_playback()
        event.accept()
