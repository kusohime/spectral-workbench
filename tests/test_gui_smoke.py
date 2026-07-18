from __future__ import annotations

import numpy as np
from PySide6 import QtWidgets

from spectral_workbench.audio import InputDevice, RecorderState
from spectral_workbench.models import (
    AnalysisMode,
    AudioData,
    FundamentalCandidate,
    ReductionSettings,
    SpectralPeak,
)
from spectral_workbench.ui import main_window as main_window_module
from spectral_workbench.ui.main_window import MainWindow


def test_main_window_exposes_three_distinct_modes_and_core_views(qtbot) -> None:
    window = MainWindow(discover_devices=False)
    qtbot.addWidget(window)
    window.show()

    assert window.windowTitle() == "Spectral Workbench"
    assert window.mode_combo.count() == 3
    assert window.mode_combo.itemData(0) == AnalysisMode.SPECTRAL
    assert window.mode_combo.itemData(1) == AnalysisMode.MONOPHONIC
    assert window.mode_combo.itemData(2) == AnalysisMode.POLYPHONIC
    assert window.result_tabs.count() == 3
    assert window.results_table.isSortingEnabled()
    assert window.export_combo.count() == 7
    assert not window.analyze_button.isEnabled()

    window.mode_combo.setCurrentIndex(2)
    assert "Experimental" in window.mode_explanation.text()
    window.mode_combo.setCurrentIndex(0)
    assert "directly measured" in window.mode_explanation.text()

    window.tuning.custom_edo = 31
    window.reduction_settings = ReductionSettings(
        min_frequency=111.0,
        max_frequency=2_222.0,
        amplitude_threshold_db=-55.0,
        quantize_divisions=19,
    )
    window._sync_controls_from_state()
    assert window.custom_edo.value() == 31
    assert window.reduction_custom_edo.value() == 19
    restored = window._reduction_from_controls()
    assert restored.min_frequency == 111.0
    assert restored.max_frequency == 2_222.0
    assert restored.amplitude_threshold_db == -55.0
    assert restored.quantize_divisions == 19


def test_offscreen_spectral_analysis_populates_plots_table_and_pitch_stack(qtbot) -> None:
    sample_rate = 44_100
    time = np.arange(round(0.65 * sample_rate)) / sample_rate
    samples = 0.5 * np.sin(2 * np.pi * 440 * time)
    audio = AudioData(samples.astype(np.float32), sample_rate, display_name="GUI sine")

    window = MainWindow(discover_devices=False)
    qtbot.addWidget(window)
    window.show()
    window.set_audio(audio)
    window.window_size.setCurrentIndex(window.window_size.findData(2048))
    window.hop_size.setCurrentIndex(window.hop_size.findData(256))
    window.max_frequency.setValue(2_000)
    window.smoothing.setValue(0)

    window.start_analysis()
    qtbot.waitUntil(lambda: window.result is not None, timeout=15_000)
    QtWidgets.QApplication.processEvents()

    assert window.result is not None
    assert window.result.tracks
    assert window.audio_display.spectrogram is window.result.spectrogram
    assert window.results_table.rowCount() > 0
    assert window.spectrum_panel.spectrogram is window.result.spectrogram
    assert window.pitch_stack._items
    assert window.fundamental_candidates.count() >= 1
    assert "Analysis complete" in window.status_label.text()

    average_objects = [
        window.results_table.item(row, 0).data(256)
        for row in range(window.results_table.rowCount())
    ]
    assert any(isinstance(item, SpectralPeak) for item in average_objects)
    assert any(item in window.result.tracks for item in average_objects)

    window.spectrum_panel.frame_button.setChecked(True)
    window.spectrum_panel.frame_slider.setValue(
        window.spectrum_panel.frame_slider.maximum() // 2
    )
    QtWidgets.QApplication.processEvents()
    frame_index = window.spectrum_panel.frame_slider.value()
    frame_objects = [
        window.results_table.item(row, 0).data(256)
        for row in range(window.results_table.rowCount())
    ]
    frame_peaks = [item for item in frame_objects if isinstance(item, SpectralPeak)]
    assert frame_peaks
    assert all(item.frame_index == frame_index for item in frame_peaks)

    window.reference_frequency.setValue(442.0)
    assert window.result.tuning.reference_frequency == 442.0
    assert window.result.tracks[0].pitch is not None

    window.result.fundamental_candidates = [
        FundamentalCandidate(110.0, 0.9, 5, 1.0),
        FundamentalCandidate(220.0, 0.8, 3, 0.8),
    ]
    window._populate_fundamental_candidates()
    window.manual_fundamental.setValue(123.0)
    window.fundamental_candidates.setCurrentIndex(1)
    assert window.manual_fundamental.value() == 0.0
    window.apply_selected_fundamental()
    assert window.result.selected_fundamental_hz == 220.0

    longer = AudioData(
        np.zeros(3 * sample_rate, dtype=np.float32),
        sample_rate,
        display_name="Longer audio",
    )
    generation = window.analysis_generation
    window.set_audio(longer)
    assert window.analysis_generation == generation + 1
    assert window.audio_display.selection()[1] == 3.0
    assert window.result is None


def test_recording_uses_selected_device_default_sample_rate(qtbot, monkeypatch) -> None:
    device = InputDevice(
        index=7,
        name="44.1 kHz microphone",
        max_input_channels=1,
        default_sample_rate=44_100.0,
        is_default=True,
    )
    captured: dict[str, object] = {}

    class FakeRecorder:
        def __init__(self, **arguments) -> None:
            captured.update(arguments)
            self.state = RecorderState.IDLE

        def start(self) -> None:
            self.state = RecorderState.RECORDING

    monkeypatch.setattr(main_window_module, "list_input_devices", lambda: [device])
    monkeypatch.setattr(main_window_module, "MicrophoneRecorder", FakeRecorder)
    window = MainWindow(discover_devices=False)
    qtbot.addWidget(window)
    window.refresh_input_devices()
    window.start_recording()

    assert captured["device"] == 7
    assert captured["sample_rate"] == 44_100
    assert "44,100 Hz" in window.status_label.text()
    window.recorder = None
