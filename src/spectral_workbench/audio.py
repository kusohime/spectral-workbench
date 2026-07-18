"""Local audio import, recording, resampling, and playback helpers.

This module deliberately has no Qt dependency.  The PortAudio callbacks only
move audio between NumPy arrays and an in-memory queue; file writing and user
callbacks happen outside the real-time callback.
"""

from __future__ import annotations

import importlib
import math
import os
import queue
import struct
import tempfile
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import suppress
from dataclasses import dataclass
from enum import StrEnum
from io import BytesIO
from pathlib import Path
from typing import Any, Protocol, TypeAlias

import numpy as np
from numpy.typing import NDArray

from .models import AudioData

PathLike: TypeAlias = str | os.PathLike[str]
FloatSamples: TypeAlias = NDArray[np.float32]


class AudioError(RuntimeError):
    """Base error for an audio operation."""


class AudioBackendUnavailable(AudioError):
    """Raised when an optional local audio backend is unavailable."""


class AudioImportError(AudioError):
    """Raised when a source cannot be decoded."""


class RecordingStateError(AudioError):
    """Raised for an invalid microphone-recorder state transition."""


class PlaybackStateError(AudioError):
    """Raised for an invalid playback operation."""


def _load_module(name: str, purpose: str) -> Any:
    try:
        return importlib.import_module(name)
    except (ImportError, OSError) as exc:
        raise AudioBackendUnavailable(
            f"{purpose} requires the optional {name!r} audio backend"
        ) from exc


def _decode_with_soundfile(path: Path) -> tuple[FloatSamples, int, dict[str, Any]]:
    soundfile = _load_module("soundfile", "Lossless audio import")
    try:
        samples, sample_rate = soundfile.read(
            str(path), dtype="float32", always_2d=True
        )
        info = soundfile.info(str(path))
    except Exception as exc:
        raise AudioImportError(f"SoundFile could not decode {path.name}: {exc}") from exc

    metadata = {
        "decoder": "soundfile",
        "format": str(getattr(info, "format", "")),
        "subtype": str(getattr(info, "subtype", "")),
    }
    return np.ascontiguousarray(samples, dtype=np.float32), int(sample_rate), metadata


def _frame_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _decode_with_pyav(path: Path) -> tuple[FloatSamples, int, dict[str, Any]]:
    av = _load_module("av", "Compressed audio import")
    chunks: list[FloatSamples] = []

    try:
        with av.open(str(path)) as container:
            streams = [stream for stream in container.streams if stream.type == "audio"]
            if not streams:
                raise AudioImportError(f"No audio stream was found in {path.name}")
            stream = streams[0]
            codec = getattr(getattr(stream, "codec_context", None), "name", "")
            rate = int(
                getattr(getattr(stream, "codec_context", None), "sample_rate", 0)
                or getattr(stream, "rate", 0)
                or 0
            )
            layout = getattr(getattr(stream, "layout", None), "name", None)
            resampler = None

            for frame in container.decode(stream):
                frame_rate = int(getattr(frame, "sample_rate", 0) or rate)
                if frame_rate <= 0:
                    raise AudioImportError("The decoded stream has no valid sample rate")
                if rate <= 0:
                    rate = frame_rate
                if layout is None:
                    layout = getattr(getattr(frame, "layout", None), "name", None)
                if resampler is None:
                    # A planar float format has a predictable channels x frames array.
                    resampler = av.audio.resampler.AudioResampler(
                        format="fltp", layout=layout or frame.layout, rate=rate
                    )
                for converted in _frame_list(resampler.resample(frame)):
                    array = np.asarray(converted.to_ndarray(), dtype=np.float32)
                    if array.ndim == 1:
                        array = array[None, :]
                    chunks.append(np.ascontiguousarray(array.T))

            if resampler is not None:
                for converted in _frame_list(resampler.resample(None)):
                    array = np.asarray(converted.to_ndarray(), dtype=np.float32)
                    if array.ndim == 1:
                        array = array[None, :]
                    chunks.append(np.ascontiguousarray(array.T))
    except AudioError:
        raise
    except Exception as exc:
        raise AudioImportError(f"PyAV could not decode {path.name}: {exc}") from exc

    if not chunks or rate <= 0:
        raise AudioImportError(f"The audio stream in {path.name} contained no samples")
    return (
        np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32),
        rate,
        {"decoder": "pyav", "codec": str(codec), "container": path.suffix.lower()[1:]},
    )


def import_audio(path: PathLike) -> AudioData:
    """Decode an audio file without changing its channel layout.

    SoundFile is preferred for WAV, AIFF, and FLAC.  PyAV is the fallback and
    supplies practical MP3/M4A support.  Both backends are tried so a file with
    an unusual extension can still be opened based on its contents.
    """

    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(source)
    source = source.resolve()

    soundfile_error: Exception | None = None
    try:
        samples, sample_rate, metadata = _decode_with_soundfile(source)
    except (AudioBackendUnavailable, AudioImportError) as exc:
        soundfile_error = exc
        try:
            samples, sample_rate, metadata = _decode_with_pyav(source)
        except (AudioBackendUnavailable, AudioImportError) as av_error:
            raise AudioImportError(
                f"Could not import {source.name}. SoundFile: {soundfile_error}. "
                f"PyAV: {av_error}"
            ) from av_error

    metadata = dict(metadata)
    metadata["source_suffix"] = source.suffix.lower()
    return AudioData(
        samples=samples,
        sample_rate=sample_rate,
        source_path=source,
        display_name=source.name,
        recorded=False,
        metadata=metadata,
    )


# A descriptive alias used by application-service code.
load_audio = import_audio


def _float_wav_bytes(audio: AudioData) -> bytes:
    """Create a standards-compliant IEEE-float WAV without disk I/O."""

    samples = np.asarray(audio.samples, dtype="<f4", order="C")
    payload = samples.tobytes(order="C")
    channels = audio.channels
    block_align = channels * 4
    byte_rate = audio.sample_rate * block_align
    fmt = struct.pack(
        "<HHIIHH", 3, channels, audio.sample_rate, byte_rate, block_align, 32
    )
    riff_size = 4 + (8 + len(fmt)) + (8 + len(payload))
    return b"".join(
        (
            b"RIFF",
            struct.pack("<I", riff_size),
            b"WAVE",
            b"fmt ",
            struct.pack("<I", len(fmt)),
            fmt,
            b"data",
            struct.pack("<I", len(payload)),
            payload,
        )
    )


def _audio_to_wav_bytes(audio: AudioData, subtype: str = "FLOAT") -> bytes:
    try:
        soundfile = _load_module("soundfile", "WAV encoding")
    except AudioBackendUnavailable:
        if subtype.upper() != "FLOAT":
            raise
        return _float_wav_bytes(audio)

    output = BytesIO()
    try:
        soundfile.write(
            output,
            audio.samples,
            audio.sample_rate,
            format="WAV",
            subtype=subtype,
        )
    except Exception as exc:
        raise AudioError(f"Could not encode WAV audio: {exc}") from exc
    return output.getvalue()


def _audio_from_wav_bytes(
    data: bytes,
    *,
    display_name: str = "Recorded audio",
    metadata: Mapping[str, Any] | None = None,
) -> AudioData:
    try:
        soundfile = _load_module("soundfile", "WAV decoding")
    except AudioBackendUnavailable:
        soundfile = None

    if soundfile is not None:
        try:
            samples, sample_rate = soundfile.read(
                BytesIO(data), dtype="float32", always_2d=True
            )
            return AudioData(
                samples=samples,
                sample_rate=int(sample_rate),
                display_name=display_name,
                recorded=True,
                metadata=dict(metadata or {}),
            )
        except Exception as exc:
            raise AudioImportError(f"Could not decode embedded WAV audio: {exc}") from exc

    # Minimal parser for the float WAV produced by _float_wav_bytes.  This path
    # mainly keeps headless project tests usable when optional wheels are absent.
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise AudioImportError("Embedded audio is not a WAV file")
    offset = 12
    audio_format = channels = sample_rate = bits = 0
    payload: bytes | None = None
    while offset + 8 <= len(data):
        chunk_id = data[offset : offset + 4]
        size = struct.unpack_from("<I", data, offset + 4)[0]
        chunk = data[offset + 8 : offset + 8 + size]
        if chunk_id == b"fmt " and len(chunk) >= 16:
            audio_format, channels, sample_rate, _, _, bits = struct.unpack_from(
                "<HHIIHH", chunk
            )
        elif chunk_id == b"data":
            payload = chunk
        offset += 8 + size + (size & 1)
    if audio_format != 3 or bits != 32 or channels <= 0 or payload is None:
        raise AudioImportError("The built-in decoder only supports float32 WAV audio")
    samples = np.frombuffer(payload, dtype="<f4").reshape(-1, channels).copy()
    return AudioData(
        samples=samples,
        sample_rate=sample_rate,
        display_name=display_name,
        recorded=True,
        metadata=dict(metadata or {}),
    )


def save_wav(audio: AudioData, path: PathLike, *, subtype: str = "FLOAT") -> Path:
    """Atomically save an :class:`AudioData` object as a WAV file."""

    destination = Path(path).expanduser()
    if destination.suffix.lower() != ".wav":
        destination = destination.with_suffix(".wav")
    destination.parent.mkdir(parents=True, exist_ok=True)
    wav_data = _audio_to_wav_bytes(audio, subtype=subtype)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(wav_data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def _resample_array(
    samples: NDArray[np.floating[Any]], source_rate: int, target_rate: int
) -> FloatSamples:
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("Sample rates must be positive")
    source = np.asarray(samples, dtype=np.float32)
    if source.ndim == 1:
        source = source[:, None]
    if source.ndim != 2 or source.shape[0] == 0:
        raise ValueError("Audio samples must contain at least one frame")
    if source_rate == target_rate:
        return np.ascontiguousarray(source.copy())

    try:
        signal = importlib.import_module("scipy.signal")
    except (ImportError, OSError):
        signal = None

    if signal is not None:
        divisor = math.gcd(source_rate, target_rate)
        result = signal.resample_poly(
            source, target_rate // divisor, source_rate // divisor, axis=0
        )
    else:
        # Linear interpolation is a dependency-free safety net.  Installed builds
        # use SciPy's polyphase antialiasing path above.
        target_frames = max(1, int(round(source.shape[0] * target_rate / source_rate)))
        positions = np.arange(target_frames, dtype=np.float64) * source_rate / target_rate
        source_positions = np.arange(source.shape[0], dtype=np.float64)
        result = np.empty((target_frames, source.shape[1]), dtype=np.float32)
        for channel in range(source.shape[1]):
            result[:, channel] = np.interp(
                positions, source_positions, source[:, channel], right=source[-1, channel]
            )
    return np.ascontiguousarray(np.clip(result, -1.0, 1.0), dtype=np.float32)


def resample_for_analysis(
    audio: AudioData,
    target_sample_rate: int | None = None,
    *,
    mono: bool = True,
) -> tuple[FloatSamples, int]:
    """Return a separate float32 analysis buffer and its sample rate.

    The original :class:`AudioData` is never modified.  A mono buffer is the
    default because spectral and pitch analysis operate on one signal; callers
    may request a channel-preserving copy with ``mono=False``.
    """

    rate = audio.sample_rate if target_sample_rate is None else int(target_sample_rate)
    source = audio.mono[:, None] if mono else audio.samples
    result = _resample_array(source, audio.sample_rate, rate)
    if mono:
        return np.ascontiguousarray(result[:, 0]), rate
    return result, rate


prepare_analysis_audio = resample_for_analysis


@dataclass(frozen=True, slots=True)
class InputDevice(Mapping[str, Any]):
    """A small, UI-neutral description of a microphone input device."""

    index: int
    name: str
    max_input_channels: int
    default_sample_rate: float
    host_api: int | None = None
    is_default: bool = False

    def __getitem__(self, key: str) -> Any:
        if key == "hostapi":
            key = "host_api"
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc

    def __iter__(self) -> Iterator[str]:
        return iter(
            (
                "index",
                "name",
                "max_input_channels",
                "default_sample_rate",
                "host_api",
                "is_default",
            )
        )

    def __len__(self) -> int:
        return 6


def list_input_devices() -> list[InputDevice]:
    """List PortAudio devices that expose at least one input channel."""

    sounddevice = _load_module("sounddevice", "Microphone discovery")
    try:
        devices = sounddevice.query_devices()
        default_input = getattr(getattr(sounddevice, "default", None), "device", (None, None))
        if isinstance(default_input, (tuple, list)):
            default_input = default_input[0]
    except Exception as exc:
        raise AudioError(f"Could not query input devices: {exc}") from exc

    result: list[InputDevice] = []
    for index, raw in enumerate(devices):
        channels = int(raw.get("max_input_channels", 0))
        if channels <= 0:
            continue
        result.append(
            InputDevice(
                index=index,
                name=str(raw.get("name", f"Input {index}")),
                max_input_channels=channels,
                default_sample_rate=float(raw.get("default_samplerate", 0.0)),
                host_api=(int(raw["hostapi"]) if raw.get("hostapi") is not None else None),
                is_default=index == default_input,
            )
        )
    return result


class RecorderState(StrEnum):
    IDLE = "idle"
    RECORDING = "recording"
    PAUSED = "paused"
    STOPPED = "stopped"


class _InputStream(Protocol):
    def start(self) -> Any: ...

    def stop(self) -> Any: ...

    def close(self) -> Any: ...


StreamFactory = Callable[..., _InputStream]
LevelCallback = Callable[[float], None]
ClippingCallback = Callable[[bool], None]
MeterCallback = Callable[[float, float, bool], None]


_QUEUE_STOP = object()


class MicrophoneRecorder:
    """In-memory microphone recorder with an explicit state machine.

    ``level_callback`` receives a linear peak in the range 0..1.
    ``clipping_callback`` is called with ``True`` for each clipping block.
    ``meter_callback`` additionally receives peak, RMS dBFS, and clipping state.
    Those user callbacks run on a monitor thread, never in PortAudio's callback.
    """

    def __init__(
        self,
        *,
        device: int | str | None = None,
        sample_rate: int = 48_000,
        channels: int = 1,
        block_size: int = 1024,
        clipping_threshold: float = 0.999,
        level_callback: LevelCallback | None = None,
        clipping_callback: ClippingCallback | None = None,
        meter_callback: MeterCallback | None = None,
        stream_factory: StreamFactory | None = None,
        max_queued_blocks: int = 512,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("Sample rate must be positive")
        if channels <= 0:
            raise ValueError("Channel count must be positive")
        if block_size <= 0:
            raise ValueError("Block size must be positive")
        if not 0.0 < clipping_threshold <= 1.0:
            raise ValueError("Clipping threshold must be in the range (0, 1]")

        self.device = device
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.block_size = int(block_size)
        self.clipping_threshold = float(clipping_threshold)
        self.level_callback = level_callback
        self.clipping_callback = clipping_callback
        self.meter_callback = meter_callback
        self._stream_factory = stream_factory
        self._max_queued_blocks = int(max_queued_blocks)

        self._lock = threading.RLock()
        self._state = RecorderState.IDLE
        self._stream: _InputStream | None = None
        self._queue: queue.Queue[object] = queue.Queue(maxsize=max_queued_blocks)
        self._worker: threading.Thread | None = None
        self._chunks: list[FloatSamples] = []
        self._result: AudioData | None = None
        self._status_messages: list[str] = []
        self._dropped_blocks = 0

    @property
    def state(self) -> RecorderState:
        with self._lock:
            return self._state

    @property
    def recorded_frames(self) -> int:
        with self._lock:
            return sum(chunk.shape[0] for chunk in self._chunks)

    @property
    def duration(self) -> float:
        return self.recorded_frames / self.sample_rate

    @property
    def status_messages(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._status_messages)

    @property
    def dropped_blocks(self) -> int:
        with self._lock:
            return self._dropped_blocks

    @property
    def result(self) -> AudioData | None:
        with self._lock:
            return self._result

    def _make_stream(self) -> _InputStream:
        factory = self._stream_factory
        if factory is None:
            sounddevice = _load_module("sounddevice", "Microphone recording")
            factory = sounddevice.InputStream
        return factory(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            blocksize=self.block_size,
            device=self.device,
            callback=self._audio_callback,
        )

    def start(self) -> None:
        with self._lock:
            if self._state not in (RecorderState.IDLE, RecorderState.STOPPED):
                raise RecordingStateError(f"Cannot start while recorder is {self._state}")
            self._queue = queue.Queue(maxsize=self._max_queued_blocks)
            self._chunks = []
            self._result = None
            self._status_messages = []
            self._dropped_blocks = 0
            self._state = RecorderState.RECORDING
            self._worker = threading.Thread(
                target=self._monitor_worker,
                name="spectral-workbench-recorder-monitor",
                daemon=True,
            )
            self._worker.start()
            try:
                self._stream = self._make_stream()
                self._stream.start()
            except Exception:
                self._state = RecorderState.STOPPED
                self._queue.put(_QUEUE_STOP)
                worker = self._worker
                self._worker = None
                self._stream = None
                if worker is not None:
                    worker.join(timeout=2.0)
                raise

    def pause(self) -> None:
        with self._lock:
            if self._state != RecorderState.RECORDING:
                raise RecordingStateError(f"Cannot pause while recorder is {self._state}")
            self._state = RecorderState.PAUSED
            stream = self._stream
        if stream is not None:
            try:
                stream.stop()
            except Exception as exc:
                with self._lock:
                    self._state = RecorderState.RECORDING
                raise AudioError(f"Could not pause recording: {exc}") from exc

    def resume(self) -> None:
        with self._lock:
            if self._state != RecorderState.PAUSED:
                raise RecordingStateError(f"Cannot resume while recorder is {self._state}")
            stream = self._stream
            self._state = RecorderState.RECORDING
        if stream is not None:
            try:
                stream.start()
            except Exception as exc:
                with self._lock:
                    self._state = RecorderState.PAUSED
                raise AudioError(f"Could not resume recording: {exc}") from exc

    def stop(self, *, display_name: str = "Recorded audio") -> AudioData:
        with self._lock:
            if self._state not in (RecorderState.RECORDING, RecorderState.PAUSED):
                raise RecordingStateError(f"Cannot stop while recorder is {self._state}")
            self._state = RecorderState.STOPPED
            stream = self._stream
            self._stream = None

        stream_error: Exception | None = None
        if stream is not None:
            try:
                stream.stop()
            except Exception as exc:
                stream_error = exc
            try:
                stream.close()
            except Exception as exc:
                stream_error = stream_error or exc

        # FIFO ordering ensures all captured blocks are processed first.
        self._queue.put(_QUEUE_STOP)
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.join(timeout=5.0)
            if worker.is_alive():
                raise AudioError("The microphone monitor thread did not stop")

        with self._lock:
            chunks = list(self._chunks)
        if not chunks:
            raise AudioError("No microphone audio was captured")
        samples = np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)
        result = AudioData(
            samples=samples,
            sample_rate=self.sample_rate,
            display_name=display_name,
            recorded=True,
            metadata={
                "input_device": self.device,
                "dropped_blocks": self._dropped_blocks,
                "status_messages": list(self.status_messages),
            },
        )
        with self._lock:
            self._result = result
        if stream_error is not None:
            raise AudioError(f"Recording was captured, but the input stream failed: {stream_error}")
        return result

    def save(self, path: PathLike, *, subtype: str = "FLOAT") -> Path:
        result = self.result
        if result is None:
            raise RecordingStateError("Stop the recorder before saving")
        return save_wav(result, path, subtype=subtype)

    def _audio_callback(self, indata: Any, frames: int, time_info: Any, status: Any) -> None:
        """PortAudio callback: memory copy and arithmetic only, never disk I/O."""

        del frames, time_info
        if self._state != RecorderState.RECORDING:
            return
        try:
            block = np.asarray(indata, dtype=np.float32)
            if block.ndim == 1:
                block = block[:, None]
            if block.ndim != 2:
                return
            if block.shape[1] != self.channels:
                block = block[:, : self.channels]
                if block.shape[1] < self.channels:
                    block = np.pad(block, ((0, 0), (0, self.channels - block.shape[1])))
            copied = np.ascontiguousarray(block.copy())
            peak = float(np.max(np.abs(copied), initial=0.0))
            rms = float(np.sqrt(np.mean(np.square(copied, dtype=np.float64))))
            rms_db = 20.0 * math.log10(max(rms, 1.0e-12))
            clipped = peak >= self.clipping_threshold
            item = (copied, min(peak, 1.0), rms_db, clipped, str(status) if status else "")
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                with self._lock:
                    self._dropped_blocks += 1
        except Exception as exc:
            # Exceptions must never escape into PortAudio's real-time thread.
            with self._lock:
                self._status_messages.append(f"Audio callback error: {exc}")

    def _monitor_worker(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is _QUEUE_STOP:
                    return
                block, peak, rms_db, clipped, status = item  # type: ignore[misc]
                with self._lock:
                    self._chunks.append(block)
                    if status:
                        self._status_messages.append(status)
                try:
                    if self.level_callback is not None:
                        self.level_callback(peak)
                    if clipped and self.clipping_callback is not None:
                        self.clipping_callback(True)
                    if self.meter_callback is not None:
                        self.meter_callback(peak, rms_db, clipped)
                except Exception as exc:
                    with self._lock:
                        self._status_messages.append(f"Meter callback error: {exc}")
            finally:
                self._queue.task_done()

    def __enter__(self) -> MicrophoneRecorder:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self.state in (RecorderState.RECORDING, RecorderState.PAUSED):
            with suppress(AudioError):
                self.stop()


# Short, discoverable alias for UI code.
Recorder = MicrophoneRecorder


class PlaybackState(StrEnum):
    IDLE = "idle"
    PLAYING = "playing"
    PAUSED = "paused"
    STOPPED = "stopped"


class _OutputStream(Protocol):
    def start(self) -> Any: ...

    def stop(self) -> Any: ...

    def close(self) -> Any: ...


OutputStreamFactory = Callable[..., _OutputStream]


class AudioPlayer:
    """Small local source-audio player with selectable looping."""

    def __init__(
        self,
        audio: AudioData | None = None,
        *,
        device: int | str | None = None,
        block_size: int = 1024,
        stream_factory: OutputStreamFactory | None = None,
        finished_callback: Callable[[], None] | None = None,
    ) -> None:
        if block_size <= 0:
            raise ValueError("Block size must be positive")
        self.audio = audio
        self.device = device
        self.block_size = int(block_size)
        self.finished_callback = finished_callback
        self._stream_factory = stream_factory
        self._stream: _OutputStream | None = None
        self._callback_stop: type[BaseException] | None = None
        self._lock = threading.RLock()
        self._state = PlaybackState.IDLE
        self._position = 0
        self._region_start = 0
        self._region_end = audio.frames if audio is not None else 0
        self._loop = False

    @property
    def state(self) -> PlaybackState:
        with self._lock:
            return self._state

    @property
    def position_seconds(self) -> float:
        with self._lock:
            return self._position / self.audio.sample_rate if self.audio is not None else 0.0

    @property
    def loop_enabled(self) -> bool:
        with self._lock:
            return self._loop

    def _seconds_to_frame(self, value: float, *, allow_endpoint: bool = True) -> int:
        if self.audio is None:
            raise PlaybackStateError("No audio has been assigned")
        maximum = self.audio.frames if allow_endpoint else max(0, self.audio.frames - 1)
        return min(maximum, max(0, int(round(float(value) * self.audio.sample_rate))))

    def set_loop(
        self,
        enabled: bool,
        *,
        start_time: float | None = None,
        end_time: float | None = None,
    ) -> None:
        with self._lock:
            if self.audio is None:
                raise PlaybackStateError("No audio has been assigned")
            start = self._region_start if start_time is None else self._seconds_to_frame(start_time)
            end = self._region_end if end_time is None else self._seconds_to_frame(end_time)
            if end <= start:
                raise ValueError("Loop end must be after loop start")
            self._region_start = start
            self._region_end = end
            self._loop = bool(enabled)
            if not start <= self._position < end:
                self._position = start

    def play(
        self,
        audio: AudioData | None = None,
        *,
        start_time: float = 0.0,
        end_time: float | None = None,
        loop: bool = False,
    ) -> None:
        self.stop(reset=False)
        with self._lock:
            if audio is not None:
                self.audio = audio
            if self.audio is None:
                raise PlaybackStateError("No audio has been assigned")
            start = self._seconds_to_frame(start_time)
            end = self.audio.frames if end_time is None else self._seconds_to_frame(end_time)
            if end <= start:
                raise ValueError("Playback end must be after playback start")
            self._region_start = start
            self._region_end = end
            self._position = start
            self._loop = bool(loop)
            self._state = PlaybackState.PLAYING
            try:
                self._stream = self._make_stream()
                self._stream.start()
            except Exception:
                self._state = PlaybackState.STOPPED
                self._stream = None
                raise

    start = play

    def _make_stream(self) -> _OutputStream:
        if self.audio is None:
            raise PlaybackStateError("No audio has been assigned")
        factory = self._stream_factory
        if factory is None:
            sounddevice = _load_module("sounddevice", "Audio playback")
            factory = sounddevice.OutputStream
            self._callback_stop = sounddevice.CallbackStop
        return factory(
            samplerate=self.audio.sample_rate,
            channels=self.audio.channels,
            dtype="float32",
            blocksize=self.block_size,
            device=self.device,
            callback=self._audio_callback,
            finished_callback=self._stream_finished,
        )

    def pause(self) -> None:
        with self._lock:
            if self._state != PlaybackState.PLAYING:
                raise PlaybackStateError(f"Cannot pause while player is {self._state}")
            self._state = PlaybackState.PAUSED
            stream = self._stream
        if stream is not None:
            stream.stop()

    def resume(self) -> None:
        with self._lock:
            if self._state != PlaybackState.PAUSED:
                raise PlaybackStateError(f"Cannot resume while player is {self._state}")
            stream = self._stream
            self._state = PlaybackState.PLAYING
        if stream is not None:
            try:
                stream.start()
            except Exception:
                with self._lock:
                    self._state = PlaybackState.PAUSED
                raise

    def seek(self, time_s: float) -> None:
        with self._lock:
            frame = self._seconds_to_frame(time_s)
            if not self._region_start <= frame < self._region_end:
                raise ValueError("Seek position is outside the active playback region")
            self._position = frame

    def stop(self, *, reset: bool = True) -> None:
        with self._lock:
            stream = self._stream
            self._stream = None
            if self._state != PlaybackState.IDLE or stream is not None:
                self._state = PlaybackState.STOPPED
            if reset:
                self._position = self._region_start
        if stream is not None:
            try:
                stream.stop()
            finally:
                stream.close()

    def _audio_callback(self, outdata: Any, frames: int, time_info: Any, status: Any) -> None:
        del time_info, status
        output = np.asarray(outdata)
        output.fill(0.0)
        completed = False
        with self._lock:
            if self._state != PlaybackState.PLAYING or self.audio is None:
                return
            written = 0
            while written < frames:
                available = self._region_end - self._position
                if available <= 0:
                    if self._loop:
                        self._position = self._region_start
                        available = self._region_end - self._region_start
                    else:
                        completed = True
                        break
                count = min(frames - written, available)
                output[written : written + count] = self.audio.samples[
                    self._position : self._position + count
                ]
                written += count
                self._position += count
            if completed:
                self._state = PlaybackState.STOPPED

        if completed and self._callback_stop is not None:
            raise self._callback_stop()

    def _stream_finished(self) -> None:
        with self._lock:
            if self._state == PlaybackState.PLAYING:
                self._state = PlaybackState.STOPPED
        if self.finished_callback is not None:
            self.finished_callback()

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> AudioPlayer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


Playback = AudioPlayer
LocalPlayback = AudioPlayer


__all__ = [
    "AudioBackendUnavailable",
    "AudioError",
    "AudioImportError",
    "AudioPlayer",
    "InputDevice",
    "LocalPlayback",
    "MicrophoneRecorder",
    "Playback",
    "PlaybackState",
    "PlaybackStateError",
    "Recorder",
    "RecorderState",
    "RecordingStateError",
    "import_audio",
    "list_input_devices",
    "load_audio",
    "prepare_analysis_audio",
    "resample_for_analysis",
    "save_wav",
]
