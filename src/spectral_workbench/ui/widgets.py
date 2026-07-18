"""Reusable widgets for the Spectral Workbench main window."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from contextlib import suppress
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ..models import (
    AnalysisResult,
    AudioData,
    EvidenceKind,
    InferredNote,
    NoteEvent,
    PartialTrack,
    ReducedPitch,
    SpectralPeak,
    SpectrogramData,
    TuningSettings,
)
from ..pitch import describe_frequency
from .styles import INFERRED, MEASURED, MUTED, TRACKED

pg.setConfigOptions(antialias=True, imageAxisOrder="row-major", background="#17191d")


class CollapsibleSection(QtWidgets.QWidget):
    """A compact section whose body can be hidden without a custom dependency."""

    def __init__(
        self,
        title: str,
        content: QtWidgets.QWidget | None = None,
        *,
        expanded: bool = False,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("collapsibleSection")
        self.toggle_button = QtWidgets.QToolButton(text=title, checkable=True, checked=expanded)
        self.toggle_button.setObjectName("sectionToggle")
        self.toggle_button.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle_button.setArrowType(
            QtCore.Qt.ArrowType.DownArrow if expanded else QtCore.Qt.ArrowType.RightArrow
        )
        self.content = content or QtWidgets.QWidget()
        self.content.setVisible(expanded)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        layout.addWidget(self.toggle_button)
        layout.addWidget(self.content)
        self.toggle_button.toggled.connect(self._set_expanded)

    @QtCore.Slot(bool)
    def _set_expanded(self, expanded: bool) -> None:
        self.content.setVisible(expanded)
        self.toggle_button.setArrowType(
            QtCore.Qt.ArrowType.DownArrow if expanded else QtCore.Qt.ArrowType.RightArrow
        )

    def isExpanded(self) -> bool:
        return self.toggle_button.isChecked()

    def setExpanded(self, expanded: bool) -> None:
        self.toggle_button.setChecked(expanded)


class LevelMeter(QtWidgets.QProgressBar):
    """A peak meter that also exposes clipping state for accessibility/tests."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("inputLevelMeter")
        self.setRange(0, 1000)
        self.setValue(0)
        self.setTextVisible(False)
        self.setFixedWidth(110)
        self.setAccessibleName("Microphone input level")
        self._clipping = False

    def set_level(self, peak: float, clipped: bool = False) -> None:
        value = int(round(1000.0 * min(1.0, max(0.0, float(peak)))))
        self.setValue(value)
        self._clipping = bool(clipped)
        color = "#e17076" if clipped else "#76c79a"
        self.setStyleSheet(f"QProgressBar::chunk {{ background: {color}; }}")
        self.setToolTip(f"Input peak {100.0 * value / 1000.0:.1f}%" + (" — clipping" if clipped else ""))

    @property
    def clipping(self) -> bool:
        return self._clipping


class FrequencyAxisItem(pg.AxisItem):
    """Frequency axis that can label logarithmic plot coordinates in hertz."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.log_frequency = False

    def tickStrings(self, values: list[float], scale: float, spacing: float) -> list[str]:
        del spacing
        frequencies = [10.0**value if self.log_frequency else value * scale for value in values]
        labels: list[str] = []
        for frequency in frequencies:
            if frequency >= 1000:
                labels.append(f"{frequency / 1000:.3g}k")
            elif frequency >= 100:
                labels.append(f"{frequency:.0f}")
            elif frequency >= 10:
                labels.append(f"{frequency:.1f}")
            else:
                labels.append(f"{frequency:.2f}")
        return labels


class AudioDisplay(QtWidgets.QWidget):
    """Aligned waveform/spectrogram display with a mirrored time selection."""

    selectionChanged = QtCore.Signal(float, float)
    cursorChanged = QtCore.Signal(float, float, float, str)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("audioDisplay")
        self.audio: AudioData | None = None
        self.spectrogram: SpectrogramData | None = None
        self.tuning = TuningSettings()
        self.frequency_min = 30.0
        self.frequency_max = 12_000.0
        self.log_frequency = False
        self._syncing_regions = False
        self._overlay_items: list[pg.GraphicsObject] = []

        self.waveform_plot = pg.PlotWidget()
        self.waveform_plot.setObjectName("waveformPlot")
        self.waveform_plot.setLabel("left", "Amplitude")
        self.waveform_plot.setLabel("bottom", "Time", units="s")
        self.waveform_plot.showGrid(x=True, y=True, alpha=0.16)
        self.waveform_plot.setMouseEnabled(x=True, y=False)
        self.waveform_plot.setMinimumHeight(115)
        self.waveform_curve = self.waveform_plot.plot(pen=pg.mkPen("#8aa6b5", width=1.0))
        self.waveform_plot.setYRange(-1.05, 1.05, padding=0)

        self.frequency_axis = FrequencyAxisItem(orientation="left")
        self.spectrogram_plot = pg.PlotWidget(axisItems={"left": self.frequency_axis})
        self.spectrogram_plot.setObjectName("spectrogramPlot")
        self.spectrogram_plot.setLabel("left", "Frequency", units="Hz")
        self.spectrogram_plot.setLabel("bottom", "Time", units="s")
        self.spectrogram_plot.showGrid(x=True, y=True, alpha=0.12)
        self.spectrogram_plot.setMouseEnabled(x=True, y=True)
        self.spectrogram_plot.setMinimumHeight(260)
        self.spectrogram_plot.setXLink(self.waveform_plot)
        self.image_item = pg.ImageItem()
        self.spectrogram_plot.addItem(self.image_item)

        selection_brush = pg.mkBrush(96, 165, 200, 38)
        selection_pen = pg.mkPen("#60a5c8", width=1.25)
        self.wave_region = pg.LinearRegionItem(
            values=(0.0, 1.0), brush=selection_brush, pen=selection_pen, swapMode="block"
        )
        self.wave_region.setObjectName = lambda *_args, **_kwargs: None  # pyqtgraph item shim
        self.spec_region = pg.LinearRegionItem(
            values=(0.0, 1.0), brush=selection_brush, pen=selection_pen, swapMode="block"
        )
        self.waveform_plot.addItem(self.wave_region)
        self.spectrogram_plot.addItem(self.spec_region)
        self.wave_region.sigRegionChanged.connect(lambda: self._region_moved(self.wave_region))
        self.spec_region.sigRegionChanged.connect(lambda: self._region_moved(self.spec_region))

        self.cursor_v = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen(255, 255, 255, 110))
        self.cursor_h = pg.InfiniteLine(angle=0, movable=False, pen=pg.mkPen(255, 255, 255, 80))
        self.cursor_v.hide()
        self.cursor_h.hide()
        self.spectrogram_plot.addItem(self.cursor_v, ignoreBounds=True)
        self.spectrogram_plot.addItem(self.cursor_h, ignoreBounds=True)
        self._mouse_proxy = pg.SignalProxy(
            self.spectrogram_plot.scene().sigMouseMoved, rateLimit=45, slot=self._mouse_moved
        )

        empty = QtWidgets.QLabel("Import or record audio to begin")
        empty.setObjectName("emptyAudioMessage")
        empty.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        empty.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        empty.setStyleSheet("color: #818893; background: transparent; font-size: 12pt;")
        self.empty_message = empty

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.waveform_plot, 1)
        layout.addWidget(self.spectrogram_plot, 3)
        empty.setParent(self.spectrogram_plot)
        empty.raise_()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self.empty_message.setGeometry(self.spectrogram_plot.rect())

    def clear(self) -> None:
        self.audio = None
        self.spectrogram = None
        self.waveform_curve.setData([], [])
        self.image_item.clear()
        self.clear_overlays()
        self.empty_message.show()

    def set_audio(self, audio: AudioData) -> None:
        self.audio = audio
        mono = np.asarray(audio.mono)
        maximum_points = 80_000
        step = max(1, int(math.ceil(mono.size / maximum_points)))
        values = mono[::step]
        times = np.arange(values.size, dtype=float) * step / audio.sample_rate
        self.waveform_curve.setData(times, values)
        self.waveform_plot.setLimits(xMin=0.0, xMax=audio.duration)
        self.spectrogram_plot.setLimits(xMin=0.0, xMax=audio.duration)
        self.waveform_plot.setXRange(0.0, max(audio.duration, 0.01), padding=0.01)
        self.wave_region.setBounds((0.0, audio.duration))
        self.spec_region.setBounds((0.0, audio.duration))
        self.set_selection(0.0, audio.duration)
        self.empty_message.hide()

    def set_spectrogram(self, spectrogram: SpectrogramData | None) -> None:
        self.spectrogram = spectrogram
        if spectrogram is None:
            self.image_item.clear()
            return
        self.empty_message.hide()
        self._render_spectrogram()

    def set_time_bounds(self, start: float, end: float) -> None:
        """Keep a saved analysis selection usable when source audio is missing."""

        lower = max(0.0, float(start))
        upper = max(lower + 0.001, float(end))
        self.waveform_plot.setLimits(xMin=0.0, xMax=upper)
        self.spectrogram_plot.setLimits(xMin=0.0, xMax=upper)
        self.wave_region.setBounds((0.0, upper))
        self.spec_region.setBounds((0.0, upper))
        self.set_selection(lower, upper)

    def set_tuning(self, tuning: TuningSettings) -> None:
        self.tuning = tuning

    def set_frequency_display(self, minimum: float, maximum: float, logarithmic: bool) -> None:
        self.frequency_min = max(0.0, float(minimum))
        self.frequency_max = max(self.frequency_min + 1.0e-6, float(maximum))
        self.log_frequency = bool(logarithmic)
        self.frequency_axis.log_frequency = self.log_frequency
        self._render_spectrogram()

    def _render_spectrogram(self) -> None:
        data = self.spectrogram
        if data is None or data.magnitude_db.size == 0:
            return
        frequencies = np.asarray(data.frequencies, dtype=float)
        lower = max(self.frequency_min, 1.0 if self.log_frequency else 0.0)
        upper = min(self.frequency_max, float(frequencies[-1]))
        if upper <= lower:
            lower, upper = (1.0, max(2.0, float(frequencies[-1])))
        mask = (frequencies >= lower) & (frequencies <= upper)
        if not np.any(mask):
            return
        source = np.asarray(data.magnitude_db[mask], dtype=float)
        source_frequencies = frequencies[mask]
        if source.shape[1] > 1800:
            column_step = int(math.ceil(source.shape[1] / 1800))
            source = source[:, ::column_step]
        if self.log_frequency:
            rows = min(900, max(128, source.shape[0]))
            target_frequencies = np.geomspace(max(1.0, lower), upper, rows)
            rendered = np.empty((rows, source.shape[1]), dtype=np.float32)
            for column in range(source.shape[1]):
                rendered[:, column] = np.interp(target_frequencies, source_frequencies, source[:, column])
            y0, y1 = math.log10(target_frequencies[0]), math.log10(target_frequencies[-1])
        else:
            if source.shape[0] > 1200:
                row_indices = np.linspace(0, source.shape[0] - 1, 1200).astype(int)
                source = source[row_indices]
                source_frequencies = source_frequencies[row_indices]
            rendered = np.asarray(source, dtype=np.float32)
            y0, y1 = float(source_frequencies[0]), float(source_frequencies[-1])
        time0 = float(data.times[0])
        time1 = float(data.times[-1])
        if len(data.times) == 1:
            time1 = time0 + max(0.01, data.hop_size / 48_000.0)
        self.image_item.setImage(rendered, autoLevels=False, levels=(-110.0, 0.0))
        with suppress(Exception):
            self.image_item.setLookupTable(pg.colormap.get("magma").getLookupTable(0.0, 1.0, 256))
        self.image_item.setRect(QtCore.QRectF(time0, y0, max(1.0e-6, time1 - time0), y1 - y0))
        self.spectrogram_plot.setYRange(y0, y1, padding=0.01)

    def selection(self) -> tuple[float, float]:
        start, end = self.wave_region.getRegion()
        return float(min(start, end)), float(max(start, end))

    def set_selection(self, start: float, end: float) -> None:
        if self.audio is not None:
            start = min(max(0.0, start), self.audio.duration)
            end = min(max(start, end), self.audio.duration)
        self._syncing_regions = True
        try:
            self.wave_region.setRegion((start, end))
            self.spec_region.setRegion((start, end))
        finally:
            self._syncing_regions = False
        self.selectionChanged.emit(float(start), float(end))

    def _region_moved(self, source: pg.LinearRegionItem) -> None:
        if self._syncing_regions:
            return
        start, end = source.getRegion()
        self._syncing_regions = True
        try:
            target = self.spec_region if source is self.wave_region else self.wave_region
            target.setRegion((start, end))
        finally:
            self._syncing_regions = False
        self.selectionChanged.emit(float(min(start, end)), float(max(start, end)))

    def _mouse_moved(self, event: Any) -> None:
        position = event[0] if isinstance(event, tuple) else event
        if self.spectrogram is None:
            return
        scene_rect = self.spectrogram_plot.plotItem.vb.sceneBoundingRect()
        if not scene_rect.contains(position):
            self.cursor_v.hide()
            self.cursor_h.hide()
            return
        point = self.spectrogram_plot.plotItem.vb.mapSceneToView(position)
        time_s = float(point.x())
        frequency_hz = 10.0 ** float(point.y()) if self.log_frequency else float(point.y())
        data = self.spectrogram
        time_index = int(np.argmin(np.abs(np.asarray(data.times) - time_s)))
        frequency_index = int(np.argmin(np.abs(np.asarray(data.frequencies) - frequency_hz)))
        amplitude_db = float(data.magnitude_db[frequency_index, time_index])
        frequency_hz = float(data.frequencies[frequency_index])
        time_s = float(data.times[time_index])
        try:
            pitch = describe_frequency(frequency_hz, self.tuning).display if frequency_hz > 0 else "—"
        except ValueError:
            pitch = "—"
        self.cursor_v.setPos(time_s)
        self.cursor_h.setPos(math.log10(max(frequency_hz, 1.0)) if self.log_frequency else frequency_hz)
        self.cursor_v.show()
        self.cursor_h.show()
        self.cursorChanged.emit(time_s, frequency_hz, amplitude_db, pitch)

    def clear_overlays(self) -> None:
        for item in self._overlay_items:
            with suppress(Exception):
                self.spectrogram_plot.removeItem(item)
        self._overlay_items.clear()

    def set_overlays(
        self,
        result: AnalysisResult | None,
        *,
        show: bool = True,
        selected_ids: set[str] | None = None,
        marked_only: bool = False,
    ) -> None:
        self.clear_overlays()
        if result is None or not show:
            return
        selected_ids = selected_ids or set()

        def included(item: Any) -> bool:
            if selected_ids and getattr(item, "id", "") not in selected_ids:
                return False
            if marked_only and not getattr(item, "marked_for_export", False):
                return False
            return bool(getattr(item, "visible", True))

        for track in result.tracks:
            if not included(track) or not track.points:
                continue
            x = np.asarray([point.time_s for point in track.points], dtype=float)
            frequencies = np.asarray([point.frequency_hz for point in track.points], dtype=float)
            y = np.log10(np.maximum(frequencies, 1.0)) if self.log_frequency else frequencies
            width = 2.4 if track.id in selected_ids else 1.25
            alpha = 110 if track.muted else 220
            curve = pg.PlotCurveItem(x=x, y=y, pen=pg.mkPen(*QtGui.QColor(TRACKED).getRgb()[:3], alpha, width=width))
            self.spectrogram_plot.addItem(curve)
            self._overlay_items.append(curve)

        if result.monophonic_contour:
            points = [point for point in result.monophonic_contour if point.voiced and point.frequency_hz]
            if points:
                x = np.asarray([point.time_s for point in points])
                frequencies = np.asarray([point.frequency_hz for point in points])
                y = np.log10(frequencies) if self.log_frequency else frequencies
                curve = pg.PlotCurveItem(x=x, y=y, pen=pg.mkPen(INFERRED, width=2.0))
                self.spectrogram_plot.addItem(curve)
                self._overlay_items.append(curve)

        if not result.tracks and result.peaks:
            peaks = [peak for peak in result.peaks if included(peak)]
            if len(peaks) > 4000:
                peaks = sorted(peaks, key=lambda peak: peak.amplitude_db, reverse=True)[:4000]
            if peaks:
                x = [peak.time_s for peak in peaks]
                frequencies = np.asarray([peak.frequency_hz for peak in peaks])
                y = np.log10(np.maximum(frequencies, 1.0)) if self.log_frequency else frequencies
                scatter = pg.ScatterPlotItem(
                    x=x,
                    y=y,
                    size=4,
                    pen=pg.mkPen(MEASURED, width=0.6),
                    brush=pg.mkBrush(88, 199, 216, 110),
                )
                self.spectrogram_plot.addItem(scatter)
                self._overlay_items.append(scatter)

        if result.inferred_notes:
            notes = [note for note in result.inferred_notes if included(note)]
            for note in notes:
                y = math.log10(max(note.frequency_hz, 1.0)) if self.log_frequency else note.frequency_hz
                line = pg.InfiniteLine(pos=y, angle=0, pen=pg.mkPen(INFERRED, width=1.4, style=QtCore.Qt.PenStyle.DashLine))
                self.spectrogram_plot.addItem(line)
                self._overlay_items.append(line)


class SpectrumPanel(QtWidgets.QWidget):
    """Frozen-frame and selected-range-average spectrum viewer."""

    frameChanged = QtCore.Signal(float)
    viewChanged = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("spectrumPanel")
        self.spectrogram: SpectrogramData | None = None
        self.region = (0.0, 0.0)
        self.frame_mode = False
        self.frame_time = 0.0

        self.plot = pg.PlotWidget()
        self.plot.setObjectName("spectrumPlot")
        self.plot.setLabel("left", "Amplitude", units="dBFS")
        self.plot.setLabel("bottom", "Frequency", units="Hz")
        self.plot.showGrid(x=True, y=True, alpha=0.15)
        self.curve = self.plot.plot(pen=pg.mkPen("#79bfd4", width=1.25))

        self.average_button = QtWidgets.QRadioButton("Average selected range")
        self.average_button.setObjectName("averageSpectrumButton")
        self.average_button.setChecked(True)
        self.frame_button = QtWidgets.QRadioButton("Freeze single frame")
        self.frame_button.setObjectName("freezeFrameButton")
        self.frame_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.frame_slider.setObjectName("spectrumFrameSlider")
        self.frame_slider.setRange(0, 0)
        self.frame_slider.setEnabled(False)
        self.time_label = QtWidgets.QLabel("No analysis")
        self.time_label.setObjectName("hint")

        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(self.average_button)
        controls.addWidget(self.frame_button)
        controls.addWidget(self.frame_slider, 1)
        controls.addWidget(self.time_label)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addLayout(controls)
        layout.addWidget(self.plot, 1)

        self.average_button.toggled.connect(self._mode_changed)
        self.frame_slider.valueChanged.connect(self._frame_changed)

    def set_data(self, spectrogram: SpectrogramData | None, region: tuple[float, float]) -> None:
        self.spectrogram = spectrogram
        self.region = region
        if spectrogram is None or not len(spectrogram.times):
            self.curve.setData([], [])
            self.frame_slider.setRange(0, 0)
            self.frame_slider.setEnabled(False)
            self.time_label.setText("No analysis")
            return
        self.frame_slider.setRange(0, len(spectrogram.times) - 1)
        self.frame_slider.setEnabled(True)
        middle = (region[0] + region[1]) / 2.0
        index = int(np.argmin(np.abs(np.asarray(spectrogram.times) - middle)))
        self.frame_slider.setValue(index)
        self.refresh()
        self.viewChanged.emit()

    def set_region(self, start: float, end: float) -> None:
        self.region = (start, end)
        if self.average_button.isChecked():
            self.refresh()
            self.viewChanged.emit()

    def _mode_changed(self, average: bool) -> None:
        self.frame_mode = not average
        self.frame_slider.setEnabled(self.spectrogram is not None and self.frame_mode)
        self.refresh()
        self.viewChanged.emit()

    def _frame_changed(self, index: int) -> None:
        if self.spectrogram is not None and 0 <= index < len(self.spectrogram.times):
            self.frame_time = float(self.spectrogram.times[index])
            if self.frame_mode:
                self.refresh()
                self.viewChanged.emit()
            self.frameChanged.emit(self.frame_time)

    def refresh(self) -> None:
        data = self.spectrogram
        if data is None or not len(data.times):
            return
        if self.frame_mode:
            index = self.frame_slider.value()
            values = np.asarray(data.magnitude_db[:, index])
            label = f"Frame at {data.times[index]:.3f} s"
        else:
            start, end = sorted(self.region)
            mask = (data.times >= start) & (data.times <= end)
            if np.any(mask):
                power = 10.0 ** (np.asarray(data.magnitude_db[:, mask], dtype=float) / 10.0)
                values = 10.0 * np.log10(np.maximum(np.mean(power, axis=1), 1.0e-12))
            else:
                index = int(np.argmin(np.abs(data.times - (start + end) / 2.0)))
                values = np.asarray(data.magnitude_db[:, index])
            label = f"Average {start:.3f}–{end:.3f} s"
        self.curve.setData(data.frequencies, values)
        self.time_label.setText(label)


class NumericTableItem(QtWidgets.QTableWidgetItem):
    """Table item with correct numeric sorting and friendly display text."""

    def __init__(self, value: float | int | None, text: str | None = None) -> None:
        if value is None:
            super().__init__(text or "—")
            self.numeric_value = math.inf
        else:
            super().__init__(text if text is not None else str(value))
            self.numeric_value = float(value)
        self.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)

    def __lt__(self, other: QtWidgets.QTableWidgetItem) -> bool:
        if isinstance(other, NumericTableItem):
            return self.numeric_value < other.numeric_value
        return super().__lt__(other)


class ResultsTable(QtWidgets.QTableWidget):
    """Sortable table preserving the underlying result object on every row."""

    COLUMNS = (
        "Evidence",
        "Frequency (Hz)",
        "Amplitude (dB)",
        "Pitch / approximation",
        "Cents",
        "Duration (s)",
        "Partial",
        "Stability",
        "Confidence",
        "Measured / expected / relative",
        "Export",
    )

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(0, len(self.COLUMNS), parent)
        self.setObjectName("resultsTable")
        self.setHorizontalHeaderLabels(self.COLUMNS)
        self.setSortingEnabled(True)
        self.setAlternatingRowColors(True)
        self.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.verticalHeader().setVisible(False)
        self.horizontalHeader().setStretchLastSection(False)
        self.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.horizontalHeader().setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeMode.Stretch)

    def populate(
        self,
        result: AnalysisResult | None,
        reduced: Sequence[ReducedPitch] | None = None,
    ) -> None:
        if result is None:
            self.populate_items([])
            return
        rows: list[Any] = []
        if result.tracks:
            rows.extend(result.tracks)
        elif result.peaks:
            # A frame-by-frame analysis can contain tens of thousands of peaks.
            # The table shows the current/strongest measurements while overlays
            # retain the complete data.
            strongest = sorted(result.peaks, key=lambda item: item.amplitude_db, reverse=True)
            rows.extend(strongest[: min(500, len(strongest))])
        rows.extend(result.note_events)
        rows.extend(result.inferred_notes)
        if reduced:
            rows.extend(reduced)
        self.populate_items(rows)

    def populate_items(self, rows: Sequence[Any]) -> None:
        """Show a caller-selected result subset without copying its model objects."""

        self.setSortingEnabled(False)
        self.setRowCount(0)
        for item in rows:
            self._append_item(item)
        self.setSortingEnabled(True)

    def _append_item(self, item: Any) -> None:
        row = self.rowCount()
        self.insertRow(row)
        kind, frequency, amplitude, pitch, cents, duration, partial, stability, confidence = self._values(item)
        kind_item = QtWidgets.QTableWidgetItem(kind)
        kind_item.setData(QtCore.Qt.ItemDataRole.UserRole, item)
        kind_item.setData(QtCore.Qt.ItemDataRole.UserRole + 1, getattr(item, "id", ""))
        color = MEASURED if "Measured" in kind else TRACKED if "Tracked" in kind else INFERRED
        kind_item.setForeground(QtGui.QColor(color))
        measured_expected = self._measured_expected(item, frequency)
        export_value = getattr(item, "marked_for_export", None)
        export_text = "Yes" if export_value else "No" if export_value is not None else "—"
        values: list[QtWidgets.QTableWidgetItem] = [
            kind_item,
            NumericTableItem(frequency, f"{frequency:.4f}" if frequency else "—"),
            NumericTableItem(amplitude, f"{amplitude:.2f}" if amplitude is not None else "—"),
            QtWidgets.QTableWidgetItem(pitch),
            NumericTableItem(cents, f"{cents:+.2f}" if cents is not None else "—"),
            NumericTableItem(duration, f"{duration:.3f}" if duration is not None else "—"),
            NumericTableItem(partial, str(partial) if partial else "—"),
            NumericTableItem(stability, f"{stability:.3f}" if stability is not None else "—"),
            NumericTableItem(confidence, f"{confidence:.3f}" if confidence is not None else "—"),
            QtWidgets.QTableWidgetItem(measured_expected),
            QtWidgets.QTableWidgetItem(export_text),
        ]
        for column, table_item in enumerate(values):
            if column and not table_item.data(QtCore.Qt.ItemDataRole.UserRole):
                table_item.setData(QtCore.Qt.ItemDataRole.UserRole, item)
            self.setItem(row, column, table_item)

    @staticmethod
    def _values(item: Any) -> tuple[str, float, float | None, str, float | None, float | None, int | None, float | None, float | None]:
        if isinstance(item, PartialTrack):
            frequency = item.average_frequency_hz
            amplitude = item.average_amplitude_db
            label = "Tracked partial"
            duration = item.duration_s
            partial = item.harmonic_number
            stability = item.frequency_stability
            confidence = item.confidence
        elif isinstance(item, SpectralPeak):
            frequency = item.frequency_hz
            amplitude = item.amplitude_db
            label = "Measured peak"
            duration = item.duration_s
            partial = item.partial_number
            stability = item.stability
            confidence = item.confidence
        elif isinstance(item, (NoteEvent, InferredNote)):
            frequency = item.average_frequency_hz if isinstance(item, NoteEvent) else item.frequency_hz
            amplitude = getattr(item, "amplitude_db", None)
            label = "Inferred note"
            duration = item.end_time - item.start_time if isinstance(item, NoteEvent) else None
            partial = None
            stability = None
            confidence = item.confidence
        elif isinstance(item, ReducedPitch):
            frequency = item.transformed_frequency_hz
            amplitude = item.amplitude_db
            label = "Reduced pitch"
            duration = None
            partial = None
            stability = item.stability
            confidence = None
        else:
            frequency = float(getattr(item, "frequency_hz", 0.0))
            amplitude = getattr(item, "amplitude_db", None)
            label = str(getattr(item, "kind", "Result"))
            duration = getattr(item, "duration_s", None)
            partial = getattr(item, "partial_number", None)
            stability = getattr(item, "stability", None)
            confidence = getattr(item, "confidence", None)
        pitch_object = getattr(item, "pitch", None)
        pitch = getattr(item, "label_override", None) or getattr(pitch_object, "display", "—")
        cents = getattr(pitch_object, "cents_from_12tet", None)
        return label, float(frequency), amplitude, pitch, cents, duration, partial, stability, confidence

    @staticmethod
    def _measured_expected(item: Any, frequency: float) -> str:
        expected = getattr(item, "expected_harmonic_hz", None)
        deviation_hz = getattr(item, "harmonic_deviation_hz", None)
        deviation_cents = getattr(item, "harmonic_deviation_cents", None)
        relative_amplitude = getattr(item, "relative_amplitude_db", None)
        relative = (
            f" · {relative_amplitude:+.2f} dB relative"
            if relative_amplitude is not None
            else ""
        )
        measured_note = getattr(item, "measured_average_frequency_hz", None)
        if measured_note is not None and not math.isclose(
            measured_note, frequency, rel_tol=1.0e-12, abs_tol=1.0e-12
        ):
            return f"measured {measured_note:.4f} Hz → displayed {frequency:.4f} Hz"
        if expected is None:
            if isinstance(item, ReducedPitch) and item.original_frequency_hz != frequency:
                return f"source {item.original_frequency_hz:.4f} Hz"
            return f"Measured value preserved{relative}"
        return (
            f"{frequency:.3f} / {expected:.3f} Hz · {deviation_hz:+.3f} Hz · "
            f"{deviation_cents:+.2f} ¢{relative}"
        )

    def selected_objects(self) -> list[Any]:
        rows = sorted({index.row() for index in self.selectionModel().selectedRows()})
        objects: list[Any] = []
        for row in rows:
            item = self.item(row, 0)
            if item is not None:
                value = item.data(QtCore.Qt.ItemDataRole.UserRole)
                if value is not None:
                    objects.append(value)
        return objects

    def current_object(self) -> Any | None:
        row = self.currentRow()
        if row < 0:
            return None
        item = self.item(row, 0)
        return item.data(QtCore.Qt.ItemDataRole.UserRole) if item else None

    def selected_ids(self) -> set[str]:
        return {str(getattr(item, "id", "")) for item in self.selected_objects() if getattr(item, "id", None)}


class PitchStackView(QtWidgets.QWidget):
    """A deliberately simple vertical pitch collection, not pseudo-notation."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("pitchStackView")
        self.setMinimumHeight(230)
        self._items: list[tuple[float, str, str, float | None]] = []
        self._empty_text = "Analyze audio to build a pitch stack"

    def set_results(
        self,
        result: AnalysisResult | None,
        reduced: Sequence[ReducedPitch] | None = None,
    ) -> None:
        items: list[tuple[float, str, str, float | None]] = []
        if result is not None:
            sources: Iterable[Any]
            if result.tracks:
                sources = result.tracks
            elif result.inferred_notes:
                sources = result.inferred_notes
            elif result.note_events:
                sources = result.note_events
            else:
                strongest = sorted(result.peaks, key=lambda peak: peak.amplitude_db, reverse=True)
                sources = strongest[:24]
            for source in sources:
                frequency = getattr(source, "average_frequency_hz", None) or getattr(source, "frequency_hz", 0.0)
                if not frequency:
                    continue
                pitch = getattr(source, "pitch", None)
                name = getattr(source, "label_override", None) or getattr(pitch, "display", f"{frequency:.2f} Hz")
                kind = str(getattr(source, "kind", EvidenceKind.MEASURED_PEAK))
                items.append((float(frequency), name, kind, None))
        if reduced:
            for item in reduced:
                name = item.pitch.display if item.pitch else f"{item.transformed_frequency_hz:.2f} Hz"
                items.append((item.transformed_frequency_hz, name, "reduced", item.original_frequency_hz))
        self._items = sorted(items, key=lambda item: item[0])
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QtGui.QColor("#191b20"))
        margin_left, margin_right, margin_y = 78, 36, 25
        inner = self.rect().adjusted(margin_left, margin_y, -margin_right, -margin_y)
        painter.setPen(QtGui.QPen(QtGui.QColor("#343943"), 1))
        for index in range(5):
            y = inner.center().y() - 20 + index * 10
            painter.drawLine(inner.left(), y, inner.right(), y)
        if not self._items:
            painter.setPen(QtGui.QColor(MUTED))
            painter.drawText(self.rect(), QtCore.Qt.AlignmentFlag.AlignCenter, self._empty_text)
            return
        frequencies = [item[0] for item in self._items]
        midi_values = [69.0 + 12.0 * math.log2(frequency / 440.0) for frequency in frequencies]
        minimum, maximum = min(midi_values), max(midi_values)
        if maximum - minimum < 12.0:
            middle = (minimum + maximum) / 2.0
            minimum, maximum = middle - 6.0, middle + 6.0
        for index, (item, midi) in enumerate(zip(self._items, midi_values, strict=True)):
            frequency, name, kind, original = item
            y = inner.bottom() - (midi - minimum) / (maximum - minimum) * inner.height()
            x = inner.left() + (index % 3) * 10
            color = INFERRED if "inferred" in kind else TRACKED if "track" in kind else MEASURED
            if kind == "reduced":
                color = "#76c79a"
            painter.setPen(QtGui.QPen(QtGui.QColor(color), 2))
            painter.drawLine(x, int(y), x + 25, int(y))
            painter.setPen(QtGui.QColor("#dfe3e8"))
            suffix = f"  {frequency:.2f} Hz"
            if original is not None and abs(original - frequency) > 1.0e-8:
                suffix += f"  (source {original:.2f})"
            painter.drawText(x + 31, int(y) + 4, name + suffix)


__all__ = [
    "AudioDisplay",
    "CollapsibleSection",
    "FrequencyAxisItem",
    "LevelMeter",
    "NumericTableItem",
    "PitchStackView",
    "ResultsTable",
    "SpectrumPanel",
]
