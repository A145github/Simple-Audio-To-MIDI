"""Drag-and-drop desktop interface for the audio-to-MIDI converter."""

from __future__ import annotations

import bisect
import ctypes
import math
import queue
import sys
import threading
import tkinter as tk
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText
from typing import Any, Callable, Protocol, TypeAlias, cast

import mido
import numpy as np
import sounddevice as sd
from PIL import Image, ImageDraw, ImageTk
from tkinterdnd2 import DND_FILES, TkinterDnD

from audio_to_midi import (
    DEFAULT_HOP_LENGTH_MS,
    DEFAULT_TILT_DB_PER_OCTAVE,
    FFT_RESOLUTIONS,
    MAX_TILT_DB_PER_OCTAVE,
    MIN_TILT_DB_PER_OCTAVE,
    N_FFT,
    SAMPLE_RATE,
    Notes,
    analyze_audio,
    get_audio_duration,
    save_notes_as_midi,
    transform_notes,
    validate_audio_filter_cutoffs,
)


AnalysisResult: TypeAlias = tuple[Notes | None, str | None]
PreviewLodSpan: TypeAlias = tuple[int, int, int]
PREVIEW_COLORS = (
    "#4cc9f0", "#72efdd", "#80ed99", "#b8f26b",
    "#f9c74f", "#f9844a", "#f3729b", "#c77dff",
    "#9b8cff", "#7aa2f7", "#5dd9c1", "#a0d995",
)
PLAYBACK_SAMPLE_RATE = 22050
SOUND_PRESETS = ("None", "Electric piano", "Basic piano")
PREVIEW_LOD_NOTE_WIDTH_THRESHOLD_PX = 3.0
PREVIEW_LOD_TIME_BIN_WIDTH_PX = 3.0
PREVIEW_LOD_PITCH_GROUP_HEIGHT_PX = 3.0


def _preview_lod_spans(
    notes: Notes,
    *,
    duration: float,
    plot_width: float,
    row_height: float,
    pitch_max: int,
) -> tuple[int, list[PreviewLodSpan]]:
    pitch_group_size = max(
        1, math.ceil(PREVIEW_LOD_PITCH_GROUP_HEIGHT_PX / row_height)
    )
    grouped_intervals: dict[int, list[tuple[int, int]]] = {}
    for pitch, intervals in notes.items():
        pitch_group = (pitch_max - pitch) // pitch_group_size
        for start, end, _ in intervals:
            x_start = start / duration * plot_width
            width = max(2.0, (end - start) / duration * plot_width)
            if width > PREVIEW_LOD_NOTE_WIDTH_THRESHOLD_PX:
                continue
            first_bin = math.floor(x_start / PREVIEW_LOD_TIME_BIN_WIDTH_PX)
            last_bin = max(
                first_bin,
                math.ceil(
                    (x_start + width) / PREVIEW_LOD_TIME_BIN_WIDTH_PX
                )
                - 1,
            )
            grouped_intervals.setdefault(pitch_group, []).append(
                (first_bin, last_bin)
            )

    spans: list[PreviewLodSpan] = []
    for pitch_group, intervals in grouped_intervals.items():
        intervals.sort()
        start, end = intervals[0]
        for next_start, next_end in intervals[1:]:
            if next_start <= end + 1:
                end = max(end, next_end)
                continue
            spans.append((pitch_group, start, end))
            start, end = next_start, next_end
        spans.append((pitch_group, start, end))
    return pitch_group_size, spans


def _render_preview_notes_image(
    notes: Notes,
    *,
    duration: float,
    plot_width: float,
    plot_height: float,
    row_height: float,
    pitch_min: int,
    pitch_max: int,
) -> Image.Image:
    image = Image.new(
        "RGBA",
        (max(1, math.ceil(plot_width)), max(1, math.ceil(plot_height))),
        (0, 0, 0, 0),
    )
    draw = ImageDraw.Draw(image)
    pitch_group_size, lod_spans = _preview_lod_spans(
        notes,
        duration=duration,
        plot_width=plot_width,
        row_height=row_height,
        pitch_max=pitch_max,
    )

    for pitch_group, first_bin, last_bin in lod_spans:
        pitch = pitch_max - (
            pitch_group * pitch_group_size
            + (pitch_group_size - 1) // 2
        )
        pitch = min(max(pitch, pitch_min), pitch_max)
        group_y = pitch_group * pitch_group_size * row_height
        group_height = min(
            pitch_group_size * row_height,
            plot_height - group_y,
        )
        bar_padding = min(3.0, group_height * 0.15)
        x1 = first_bin * PREVIEW_LOD_TIME_BIN_WIDTH_PX
        x2 = min(
            (last_bin + 1) * PREVIEW_LOD_TIME_BIN_WIDTH_PX,
            plot_width,
        )
        y1 = group_y + bar_padding
        y2 = max(
            group_y + group_height - bar_padding,
            group_y + bar_padding + 1,
        )
        draw.rectangle(
            (
                math.floor(x1),
                math.floor(y1),
                max(math.floor(x1) + 1, math.ceil(max(x2, x1 + 2)) - 1),
                max(math.floor(y1) + 1, math.ceil(y2) - 1),
            ),
            fill=PREVIEW_COLORS[pitch % 12],
        )

    for pitch, intervals in notes.items():
        y = (pitch_max - pitch) * row_height
        for start, end, _ in intervals:
            x1 = start / duration * plot_width
            x2 = end / duration * plot_width
            if max(2.0, x2 - x1) <= PREVIEW_LOD_NOTE_WIDTH_THRESHOLD_PX:
                continue
            bar_padding = min(3.0, row_height * 0.15)
            y1 = y + bar_padding
            y2 = max(y + row_height - bar_padding, y + bar_padding + 1)
            draw.rectangle(
                (
                    math.floor(x1),
                    math.floor(y1),
                    max(math.floor(x1) + 1, math.ceil(max(x2, x1 + 2)) - 1),
                    max(math.floor(y1) + 1, math.ceil(y2) - 1),
                ),
                fill=PREVIEW_COLORS[pitch % 12],
            )
    return image


def _render_velocity_preview_image(
    notes: Notes,
    *,
    duration: float,
    plot_width: float,
    plot_height: float,
) -> Image.Image:
    """Render MIDI note velocities as vertical stems colored by pitch."""
    img_width = max(1, math.ceil(plot_width))
    img_height = max(1, math.ceil(plot_height))
    image = Image.new("RGBA", (img_width, img_height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    entries: list[tuple[int, float, int]] = []
    for pitch, intervals in notes.items():
        for start, _, velocity in intervals:
            entries.append((velocity, start, pitch))
    # Draw taller velocity stems first so shorter stems in front stay visible.
    entries.sort(key=lambda item: item[0], reverse=True)

    bottom_y = img_height - 1
    for velocity, start, pitch in entries:
        clamped_vel = min(max(velocity, 0), 127)
        x = min(max(round(start / duration * plot_width), 0), img_width - 1)
        y_top = min(
            max(round((1.0 - clamped_vel / 127.0) * bottom_y), 0),
            bottom_y,
        )
        color = PREVIEW_COLORS[pitch % 12]
        draw.rectangle(
            (max(0, x - 1), y_top, min(img_width - 1, x), bottom_y),
            fill=color,
        )
        draw.rectangle(
            (
                max(0, x - 2),
                max(0, y_top - 1),
                min(img_width - 1, x + 1),
                min(bottom_y, y_top + 1),
            ),
            fill=color,
        )
    return image


def synthesize_preview_audio(
    notes: Notes,
    duration_seconds: float,
    sound_preset: str,
) -> np.ndarray:
    if not np.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("Playback duration must be greater than zero.")
    if sound_preset not in SOUND_PRESETS:
        raise ValueError(f"Unknown sound preset: {sound_preset}")

    sample_count = round(duration_seconds * PLAYBACK_SAMPLE_RATE)
    if sound_preset == "None":
        return np.zeros(sample_count, dtype=np.float32)
    if sound_preset == "Electric piano":
        partials = ((1.0, 1.0, 1.8), (2.01, 0.32, 4.0), (3.98, 0.12, 7.0))
        attack_seconds = 0.008
    else:
        partials = (
            (1.0, 1.0, 2.8),
            (2.0, 0.42, 4.5),
            (3.0, 0.18, 7.0),
            (4.0, 0.07, 10.0),
        )
        attack_seconds = 0.003

    audio = np.zeros(sample_count, dtype=np.float32)
    for midi_note, intervals in notes.items():
        frequency = 440.0 * 2 ** ((midi_note - 69) / 12)
        for start, end, velocity in intervals:
            start_sample = max(0, round(start * PLAYBACK_SAMPLE_RATE))
            end_sample = min(sample_count, round(end * PLAYBACK_SAMPLE_RATE))
            if end_sample <= start_sample:
                continue

            note_times = (
                np.arange(end_sample - start_sample, dtype=np.float32)
                / PLAYBACK_SAMPLE_RATE
            )
            envelope = np.minimum(note_times / attack_seconds, 1.0)
            tone = np.zeros(note_times.size, dtype=np.float32)
            for ratio, amplitude, decay in partials:
                partial_frequency = frequency * ratio
                if partial_frequency >= PLAYBACK_SAMPLE_RATE / 2:
                    continue
                tone += amplitude * np.sin(
                    2 * np.pi * partial_frequency * note_times
                ) * np.exp(-decay * note_times)

            release_samples = min(
                round(0.025 * PLAYBACK_SAMPLE_RATE), note_times.size
            )
            if release_samples:
                envelope[-release_samples:] *= np.linspace(
                    1.0, 0.0, release_samples, endpoint=False
                )
            velocity_gain = (min(max(velocity, 1), 127) / 127) ** 1.5
            audio[start_sample:end_sample] += (
                tone * envelope * velocity_gain * 0.18
            )

    return (np.tanh(audio * 2.0) * 0.85).astype(np.float32, copy=False)


def _build_timed_midi_events(
    notes: Notes,
) -> list[tuple[float, int, mido.Message]]:
    events: list[tuple[float, int, mido.Message]] = []
    for pitch, intervals in notes.items():
        clamped_pitch = min(max(int(pitch), 0), 127)
        for start, end, velocity in intervals:
            on_time = max(0.0, float(start))
            off_time = max(on_time, float(end))
            clamped_vel = min(max(int(velocity), 1), 127)
            events.append(
                (
                    on_time,
                    1,
                    mido.Message(
                        "note_on",
                        note=clamped_pitch,
                        velocity=clamped_vel,
                        time=on_time,
                    ),
                )
            )
            events.append(
                (
                    off_time,
                    0,
                    mido.Message(
                        "note_off",
                        note=clamped_pitch,
                        velocity=0,
                        time=off_time,
                    ),
                )
            )
    events.sort(key=lambda item: (item[0], item[1]))
    return events


class _WinMMMidiOutCapsW(ctypes.Structure):
    _fields_ = [
        ("wMid", ctypes.c_uint16),
        ("wPid", ctypes.c_uint16),
        ("vDriverVersion", ctypes.c_uint32),
        ("szPname", ctypes.c_wchar * 32),
        ("wTechnology", ctypes.c_uint16),
        ("wVoices", ctypes.c_uint16),
        ("wNotes", ctypes.c_uint16),
        ("wChannelMask", ctypes.c_uint16),
        ("dwSupport", ctypes.c_uint32),
    ]


class _WinMMMidiOutput:
    """Minimal Windows winmm MIDI output port for sending short messages."""

    def __init__(self, device_id: int, name: str) -> None:
        self.name = name
        self._winmm = ctypes.windll.winmm
        handle = ctypes.c_void_p()
        result = self._winmm.midiOutOpen(
            ctypes.byref(handle), device_id, 0, 0, 0
        )
        if result != 0:
            raise OSError(f"Could not open MIDI output '{name}' (error {result}).")
        self._handle: ctypes.c_void_p | None = handle

    def send(self, message: mido.Message) -> None:
        if self._handle is None:
            return
        raw = message.bytes()
        if not raw or len(raw) > 3:
            return
        packed = raw[0]
        if len(raw) > 1:
            packed |= raw[1] << 8
        if len(raw) > 2:
            packed |= raw[2] << 16
        self._winmm.midiOutShortMsg(self._handle, packed)

    def reset(self) -> None:
        if self._handle is not None:
            self._winmm.midiOutReset(self._handle)

    def close(self) -> None:
        if self._handle is not None:
            self._winmm.midiOutReset(self._handle)
            self._winmm.midiOutClose(self._handle)
            self._handle = None


def _get_winmm_midi_output_names() -> list[str]:
    if sys.platform != "win32":
        return []
    winmm = ctypes.windll.winmm
    count = winmm.midiOutGetNumDevs()
    names: list[str] = []
    for device_id in range(count):
        caps = _WinMMMidiOutCapsW()
        if (
            winmm.midiOutGetDevCapsW(
                device_id, ctypes.byref(caps), ctypes.sizeof(caps)
            )
            == 0
        ):
            names.append(caps.szPname)
    return names


def get_midi_output_names() -> list[str]:
    try:
        names = list(mido.get_output_names())
    except Exception:
        names = []
    for name in _get_winmm_midi_output_names():
        if name not in names:
            names.append(name)
    return names


def open_midi_output(name: str) -> Any:
    try:
        return mido.open_output(name)
    except Exception:
        pass
    if sys.platform == "win32":
        winmm = ctypes.windll.winmm
        count = winmm.midiOutGetNumDevs()
        for device_id in range(count):
            caps = _WinMMMidiOutCapsW()
            if (
                winmm.midiOutGetDevCapsW(
                    device_id, ctypes.byref(caps), ctypes.sizeof(caps)
                )
                == 0
                and caps.szPname == name
            ):
                return _WinMMMidiOutput(device_id, name)
    raise ValueError(f"MIDI output '{name}' is not available.")


class DropEvent(Protocol):
    data: str


class DropTarget(Protocol):
    def drop_target_register(self, *dndtypes: str) -> None: ...

    def dnd_bind(
        self, sequence: str, func: Callable[[DropEvent], str]
    ) -> object: ...


@dataclass(frozen=True)
class GuiEvent:
    progress: float | None = None
    log: str | None = None
    result: AnalysisResult | None = None
    preview_id: int | None = None
    duration_seconds: float | None = None


@dataclass(frozen=True)
class PreviewRasterResult:
    request_id: int
    image: Image.Image | None = None
    error: str | None = None
    kind: str = "midi"


@dataclass(frozen=True)
class AnalysisSettings:
    n_fft: int
    hop_length_ms: float
    velocity_low_cut: int
    tilt_db_per_octave: float
    audio_low_cut_hz: int
    audio_high_cut_hz: int


class AudioToMidiApp:
    _PREVIEW_LEFT_MARGIN = 52
    _PREVIEW_TOP_MARGIN = 24
    _PREVIEW_BOTTOM_MARGIN = 12
    _DEFAULT_VELOCITY_SHIFT = 0.0
    _DEFAULT_DYNAMICS_PERCENT = 100.0

    def __init__(self, root: TkinterDnD.Tk) -> None:
        self.root = root
        self.root.title("Audio to MIDI")
        self.root.geometry("800x800")
        self.root.minsize(620, 640)
        self.input_path: Path | None = None
        self.results: queue.Queue[GuiEvent] = queue.Queue()
        self._preview_after_id: str | None = None
        self._preview_request_id = 0
        self._preview_notes: Notes | None = None
        self._raw_preview_notes: Notes | None = None
        self._preview_render_request_id = 0
        self._preview_render_results: queue.Queue[PreviewRasterResult] = (
            queue.Queue()
        )
        self._preview_render_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="midi-preview-render"
        )
        self._preview_render_future: Future[Image.Image] | None = None
        self._preview_image_item: int | None = None
        self._preview_photo: ImageTk.PhotoImage | None = None
        self._preview_message = "Choose an audio file to preview."
        self._preview_zoom = 1.0
        self._preview_plot_size = (1.0, 1.0)
        self._preview_content_size = (1.0, 1.0)
        self._preview_timeline_duration = 0.0
        self._playhead_item: int | None = None
        self._velocity_render_request_id = 0
        self._velocity_render_future: Future[Image.Image] | None = None
        self._velocity_image_item: int | None = None
        self._velocity_photo: ImageTk.PhotoImage | None = None
        self._velocity_plot_size = (1.0, 1.0)
        self._velocity_content_size = (1.0, 1.0)
        self._velocity_playhead_item: int | None = None
        self._busy = False
        self._playback_samples: np.ndarray | None = None
        self._playback_duration = 0.0
        self._playback_cursor = 0
        self._playback_stream: sd.OutputStream | None = None
        self._playback_after_id: str | None = None
        self._is_playing = False
        self._resume_after_seek = False
        self._playback_status_reported = False
        self._midi_output_port: Any = None
        self._midi_output_events: list[tuple[float, int, mido.Message]] = []
        self._midi_output_times: list[float] = []
        self._midi_event_index = 0
        self.fft_resolution = tk.IntVar(value=N_FFT)
        self.hop_length_ms = tk.StringVar(value=f"{DEFAULT_HOP_LENGTH_MS:.2f}")
        self.velocity_low_cut = tk.IntVar(value=3)
        self.velocity_shift = tk.DoubleVar(value=self._DEFAULT_VELOCITY_SHIFT)
        self.dynamics_percent = tk.DoubleVar(
            value=self._DEFAULT_DYNAMICS_PERCENT
        )
        self.audio_low_cut_hz = tk.IntVar(value=0)
        self.audio_high_cut_hz = tk.IntVar(value=0)
        self.tilt_db_per_octave = tk.StringVar(
            value=f"{DEFAULT_TILT_DB_PER_OCTAVE:g}"
        )

        container = ttk.Frame(root, padding=20)
        container.pack(fill="both", expand=True)
        container.columnconfigure(0, weight=1)
        container.rowconfigure(5, weight=2)

        ttk.Label(
            container,
            text="Audio to MIDI",
            font=("Segoe UI", 16, "bold"),
        ).grid(row=0, column=0, sticky="w")
        ttk.Label(
            container,
            text="Drop one audio file below, or browse to choose one.",
        ).grid(row=1, column=0, sticky="w", pady=(4, 14))

        self.drop_area = tk.Label(
            container,
            text="Drop an audio file here",
            relief="groove",
            borderwidth=2,
            background="#f3f5f7",
            foreground="#263238",
            font=("Segoe UI", 11),
            height=5,
        )
        self.drop_area.grid(row=2, column=0, sticky="ew")
        drop_target = cast(DropTarget, self.drop_area)
        drop_target.drop_target_register(DND_FILES)
        drop_target.dnd_bind("<<Drop>>", self._on_drop)

        file_row = ttk.Frame(container)
        file_row.grid(row=3, column=0, sticky="ew", pady=(10, 18))
        file_row.columnconfigure(0, weight=1)
        self.file_label = ttk.Label(file_row, text="No file selected")
        self.file_label.grid(row=0, column=0, sticky="w")
        self.browse_button = ttk.Button(
            file_row, text="Browse...", command=self._browse
        )
        self.browse_button.grid(row=0, column=1, padx=(10, 0))

        self.settings_tabs = ttk.Notebook(container)
        self.settings_tabs.grid(row=4, column=0, sticky="ew")
        pre_analysis_tab = ttk.Frame(self.settings_tabs, padding=12)
        self.settings_tabs.add(pre_analysis_tab, text="Pre-Analysis")
        pre_analysis_tab.columnconfigure(1, weight=1)
        pre_analysis_tab.columnconfigure(3, weight=1)
        ttk.Label(pre_analysis_tab, text="Audio low cut (Hz)").grid(
            row=0, column=0, sticky="w", padx=(0, 6)
        )
        self.audio_low_cut_control = ttk.Spinbox(
            pre_analysis_tab,
            textvariable=self.audio_low_cut_hz,
            from_=0,
            to=SAMPLE_RATE // 2 - 1,
            increment=10,
            width=9,
        )
        self.audio_low_cut_control.grid(
            row=0, column=1, sticky="ew", padx=(0, 16)
        )
        ttk.Label(pre_analysis_tab, text="Audio high cut (Hz)").grid(
            row=0, column=2, sticky="w", padx=(0, 6)
        )
        self.audio_high_cut_control = ttk.Spinbox(
            pre_analysis_tab,
            textvariable=self.audio_high_cut_hz,
            from_=0,
            to=SAMPLE_RATE // 2 - 1,
            increment=10,
            width=9,
        )
        self.audio_high_cut_control.grid(row=0, column=3, sticky="ew")
        ttk.Label(
            pre_analysis_tab,
            text="0 disables a filter. Low cut removes frequencies below its value; high cut removes frequencies above it.",
        ).grid(row=1, column=0, columnspan=4, sticky="w", pady=(8, 0))
        self.audio_low_cut_hz.trace_add("write", self._on_setting_change)
        self.audio_high_cut_hz.trace_add("write", self._on_setting_change)

        analysis_tab = ttk.Frame(self.settings_tabs, padding=12)
        self.settings_tabs.add(analysis_tab, text="Analysis")
        for column in (1, 3, 5, 7):
            analysis_tab.columnconfigure(column, weight=1)
        ttk.Label(analysis_tab, text="FFT resolution").grid(
            row=0, column=0, sticky="w", padx=(0, 6)
        )
        self.fft_control = ttk.Combobox(
            analysis_tab,
            textvariable=self.fft_resolution,
            values=tuple(str(value) for value in FFT_RESOLUTIONS),
            state="readonly",
            width=8,
        )
        self.fft_control.grid(row=0, column=1, sticky="ew", padx=(0, 14))
        ttk.Label(analysis_tab, text="Hop length (ms)").grid(
            row=0, column=2, sticky="w", padx=(0, 6)
        )
        self.hop_control = ttk.Spinbox(
            analysis_tab,
            textvariable=self.hop_length_ms,
            from_=1,
            to=200,
            increment=0.5,
            width=8,
        )
        self.hop_control.grid(row=0, column=3, sticky="ew", padx=(0, 14))
        ttk.Label(analysis_tab, text="Velocity low cut").grid(
            row=0, column=4, sticky="w", padx=(0, 6)
        )
        self.velocity_control = ttk.Spinbox(
            analysis_tab,
            textvariable=self.velocity_low_cut,
            from_=1,
            to=127,
            increment=1,
            width=6,
        )
        self.velocity_control.grid(row=0, column=5, sticky="ew")
        ttk.Label(analysis_tab, text="Tilt (dB/oct)").grid(
            row=0, column=6, sticky="w", padx=(0, 6)
        )
        self.tilt_control = ttk.Spinbox(
            analysis_tab,
            textvariable=self.tilt_db_per_octave,
            from_=MIN_TILT_DB_PER_OCTAVE,
            to=MAX_TILT_DB_PER_OCTAVE,
            increment=0.5,
            width=7,
        )
        self.tilt_control.grid(row=0, column=7, sticky="ew")
        ttk.Label(
            analysis_tab,
            text="Mono · all qualifying frequency bins · no pitch tracking · positive tilt boosts highs",
        ).grid(row=1, column=0, columnspan=8, sticky="w", pady=(8, 0))
        self.fft_resolution.trace_add("write", self._on_setting_change)
        self.hop_length_ms.trace_add("write", self._on_setting_change)
        self.velocity_low_cut.trace_add("write", self._on_setting_change)
        self.tilt_db_per_octave.trace_add("write", self._on_setting_change)

        self.preview_summary = tk.StringVar(value="Choose an audio file to preview.")
        preview_frame = ttk.LabelFrame(container, text="Preview", padding=8)
        preview_frame.grid(row=5, column=0, sticky="nsew", pady=(12, 0))
        preview_frame.rowconfigure(1, weight=1)
        preview_frame.columnconfigure(0, weight=1)
        ttk.Label(preview_frame, textvariable=self.preview_summary).grid(
            row=0, column=0, sticky="w", pady=(0, 6)
        )
        self.preview_tabs = ttk.Notebook(preview_frame)
        self.preview_tabs.grid(row=1, column=0, sticky="nsew")

        midi_preview_tab = ttk.Frame(self.preview_tabs)
        midi_preview_tab.rowconfigure(0, weight=1)
        midi_preview_tab.columnconfigure(0, weight=1)
        self.preview_tabs.add(midi_preview_tab, text="Midi Preview")
        self.preview_canvas = self._build_preview_canvas(
            midi_preview_tab,
            on_configure=self._on_preview_resize,
        )

        velocity_preview_tab = ttk.Frame(self.preview_tabs)
        velocity_preview_tab.rowconfigure(0, weight=1)
        velocity_preview_tab.columnconfigure(0, weight=1)
        self.preview_tabs.add(velocity_preview_tab, text="Velocity Preview")
        self.velocity_canvas = self._build_preview_canvas(
            velocity_preview_tab,
            on_configure=self._on_velocity_resize,
            vertical_scroll=False,
        )

        sound_preview_tab = ttk.Frame(self.preview_tabs, padding=12)
        sound_preview_tab.columnconfigure(1, weight=1)
        self.preview_tabs.add(sound_preview_tab, text="Sound Preview")
        ttk.Label(sound_preview_tab, text="Built it sound").grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=(0, 10)
        )
        self.sound_preset = tk.StringVar(value=SOUND_PRESETS[0])
        self.sound_control = ttk.Combobox(
            sound_preview_tab,
            textvariable=self.sound_preset,
            values=SOUND_PRESETS,
            state="disabled",
            width=15,
        )
        self.sound_control.grid(row=0, column=1, sticky="w", pady=(0, 10))
        self.sound_control.bind(
            "<<ComboboxSelected>>", self._on_sound_preset_change
        )

        ttk.Label(sound_preview_tab, text="MIDI output").grid(
            row=1, column=0, sticky="w", padx=(0, 8), pady=(0, 10)
        )
        midi_output_row = ttk.Frame(sound_preview_tab)
        midi_output_row.grid(row=1, column=1, sticky="ew", pady=(0, 10))
        midi_output_row.columnconfigure(0, weight=1)
        self.midi_output_var = tk.StringVar(value="None")
        self.midi_output_control = ttk.Combobox(
            midi_output_row,
            textvariable=self.midi_output_var,
            values=("None", *get_midi_output_names()),
            state="readonly",
        )
        self.midi_output_control.grid(row=0, column=0, sticky="ew")
        self.midi_output_control.bind(
            "<<ComboboxSelected>>", self._on_midi_output_change
        )
        self.midi_output_refresh_button = ttk.Button(
            midi_output_row,
            text="Refresh",
            command=self._refresh_midi_outputs,
        )
        self.midi_output_refresh_button.grid(row=0, column=1, padx=(6, 0))

        ttk.Label(
            preview_frame,
            text="Scroll to zoom · Middle mouse drag to pan",
        ).grid(row=2, column=0, sticky="w", pady=(4, 0))
        playback_controls = ttk.Frame(preview_frame)
        playback_controls.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        playback_controls.columnconfigure(1, weight=1)
        self.playback_button = ttk.Button(
            playback_controls,
            text="Play",
            command=self._toggle_playback,
            state="disabled",
        )
        self.playback_button.grid(row=0, column=0, padx=(0, 8))
        self.playback_position = tk.DoubleVar(value=0.0)
        self.seek_scale = ttk.Scale(
            playback_controls,
            from_=0.0,
            to=1.0,
            variable=self.playback_position,
            command=self._on_seek_changed,
            state="disabled",
        )
        self.seek_scale.grid(row=0, column=1, sticky="ew", padx=(0, 8))
        self.seek_scale.bind("<ButtonPress-1>", self._on_seek_start)
        self.seek_scale.bind("<ButtonRelease-1>", self._on_seek_end)
        self.playback_time = tk.StringVar(value="0:00 / 0:00")
        ttk.Label(playback_controls, textvariable=self.playback_time).grid(
            row=0, column=2
        )
        self._render_preview(None, "Choose an audio file to preview.")

        transform_frame = ttk.Frame(self.settings_tabs, padding=8)
        self.settings_tabs.add(
            transform_frame, text="Post-Analysis"
        )
        transform_frame.columnconfigure(1, weight=1)
        transform_frame.columnconfigure(4, weight=1)
        ttk.Label(transform_frame, text="MIDI Velocity shift").grid(
            row=0, column=0, sticky="w", padx=(0, 8)
        )
        self.velocity_shift_control = ttk.Scale(
            transform_frame,
            from_=-64,
            to=64,
            variable=self.velocity_shift,
            command=self._on_transform_change,
            state="disabled",
        )
        self.velocity_shift_control.grid(
            row=0, column=1, sticky="ew", padx=(0, 8)
        )
        self.velocity_shift_label = tk.StringVar(value="+0")
        ttk.Label(transform_frame, textvariable=self.velocity_shift_label).grid(
            row=0, column=2, padx=(0, 16)
        )
        ttk.Label(transform_frame, text="MIDI Dynamics").grid(
            row=0, column=3, sticky="w", padx=(0, 8)
        )
        self.dynamics_control = ttk.Scale(
            transform_frame,
            from_=0,
            to=200,
            variable=self.dynamics_percent,
            command=self._on_transform_change,
            state="disabled",
        )
        self.dynamics_control.grid(
            row=0, column=4, sticky="ew", padx=(0, 8)
        )
        self.dynamics_label = tk.StringVar(value="100%")
        ttk.Label(transform_frame, textvariable=self.dynamics_label).grid(
            row=0, column=5
        )
        ttk.Label(
            transform_frame,
            text="Shift adds velocity points; dynamics expands or compresses around the MIDI's mean velocity. Double-click to reset.",
        ).grid(row=1, column=0, columnspan=6, sticky="w", pady=(5, 0))
        transform_frame.bind("<Double-Button-1>", self._reset_transform)
        self.velocity_shift_control.bind(
            "<Double-Button-1>", self._reset_transform
        )
        self.dynamics_control.bind(
            "<Double-Button-1>", self._reset_transform
        )

        progress_tab = ttk.Frame(self.settings_tabs, padding=6)
        self.settings_tabs.add(progress_tab, text="Progress Log")
        progress_tab.columnconfigure(0, weight=1)
        progress_tab.rowconfigure(1, weight=1)
        self.settings_tabs.bind(
            "<<NotebookTabChanged>>", self._on_settings_tab_changed
        )
        self.progress = tk.DoubleVar(value=0.0)
        self.progress_bar = ttk.Progressbar(
            progress_tab,
            variable=self.progress,
            maximum=100,
            mode="determinate",
        )
        self.progress_bar.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self.log = ScrolledText(
            progress_tab, height=7, wrap="word", state="disabled"
        )
        self.log.grid(row=1, column=0, sticky="nsew")

        footer = ttk.Frame(container)
        footer.grid(row=6, column=0, sticky="ew", pady=(12, 0))
        footer.columnconfigure(0, weight=1)
        self.status = tk.StringVar(value="Ready")
        ttk.Label(footer, textvariable=self.status).grid(
            row=0, column=0, sticky="w"
        )
        self.convert_button = ttk.Button(
            footer, text="Convert to MIDI", command=self._start_conversion
        )
        self.convert_button.grid(row=0, column=1, sticky="e")

        self.root.protocol("WM_DELETE_WINDOW", self._close_window)
        self.root.after_idle(self._resize_settings_notebook)
        self.root.after(100, self._check_results)

    def _on_settings_tab_changed(self, _event: tk.Event) -> None:
        del _event
        self.root.after_idle(self._resize_settings_notebook)

    def _resize_settings_notebook(self) -> None:
        selected_tab = self.settings_tabs.select()
        if not selected_tab:
            return
        tab = self.settings_tabs.nametowidget(selected_tab)
        tab.update_idletasks()
        self.settings_tabs.configure(height=tab.winfo_reqheight())

    def _browse(self) -> None:
        selected = filedialog.askopenfilename(
            title="Choose audio file",
            filetypes=[
                (
                    "Audio files",
                    "*.wav *.mp3 *.flac *.ogg *.aiff *.aif *.au",
                ),
                ("All files", "*.*"),
            ],
        )
        if selected:
            self._set_input(Path(selected))

    def _on_drop(self, event: DropEvent) -> str:
        dropped_paths = self.root.tk.splitlist(event.data)
        if len(dropped_paths) != 1:
            messagebox.showerror(
                "Choose one file", "Please drop one audio file at a time."
            )
            return "break"
        self._set_input(Path(dropped_paths[0]))
        return "break"

    def _set_input(self, path: Path) -> None:
        if not path.is_file():
            messagebox.showerror("File not found", f"Could not find:\n{path}")
            return
        self.input_path = path
        self.file_label.configure(text=path.name)
        self.status.set("Ready")
        self._append_log(f"Selected {path.name}")
        self._schedule_preview()

    def _schedule_preview(self) -> None:
        self._preview_request_id += 1
        request_id = self._preview_request_id
        self._reset_playback()
        self._preview_notes = None
        self._raw_preview_notes = None
        self._set_playback_controls()
        self._set_transform_controls_enabled()
        self._preview_zoom = 1.0
        if self._preview_after_id is not None:
            self.root.after_cancel(self._preview_after_id)
            self._preview_after_id = None

        if self.input_path is None:
            self.preview_summary.set("Choose an audio file to preview.")
            self._render_preview(None, "Choose an audio file to preview.")
            return

        self.preview_summary.set("Updating preview...")
        self._render_preview(None, "Updating preview...")
        if not self._busy:
            self.status.set("Updating MIDI preview...")
        self._preview_after_id = self.root.after(
            300, lambda: self._start_preview(request_id)
        )

    def _start_preview(self, request_id: int) -> None:
        self._preview_after_id = None
        if request_id != self._preview_request_id or self.input_path is None:
            return
        try:
            analysis_settings = self._read_analysis_settings()
        except ValueError as error:
            self.preview_summary.set(f"Invalid analysis settings: {error}")
            self._render_preview(None, "Enter valid analysis settings.")
            if not self._busy:
                self.status.set("Invalid analysis settings")
            return
        worker = threading.Thread(
            target=self._analyze_in_background,
            args=(self.input_path, request_id, analysis_settings),
            daemon=True,
        )
        worker.start()

    def _on_setting_change(self, *_: object) -> None:
        if self.input_path is not None:
            self._schedule_preview()

    def _read_analysis_settings(self) -> AnalysisSettings:
        try:
            settings = AnalysisSettings(
                n_fft=self.fft_resolution.get(),
                hop_length_ms=float(self.hop_length_ms.get()),
                velocity_low_cut=self.velocity_low_cut.get(),
                tilt_db_per_octave=float(self.tilt_db_per_octave.get()),
                audio_low_cut_hz=self.audio_low_cut_hz.get(),
                audio_high_cut_hz=self.audio_high_cut_hz.get(),
            )
        except (tk.TclError, ValueError) as error:
            raise ValueError("Enter valid FFT, hop length, and velocity settings.") from error
        validate_audio_filter_cutoffs(
            settings.audio_low_cut_hz, settings.audio_high_cut_hz
        )
        return settings

    def _set_transform_controls_enabled(self) -> None:
        state = (
            "normal"
            if self._raw_preview_notes and not self._busy
            else "disabled"
        )
        self.velocity_shift_control.configure(state=state)
        self.dynamics_control.configure(state=state)

    def _on_transform_change(self, _value: str) -> None:
        del _value
        velocity_shift = round(self.velocity_shift.get())
        dynamics_percent = round(self.dynamics_percent.get())
        self.velocity_shift_label.set(f"{velocity_shift:+d}")
        self.dynamics_label.set(f"{dynamics_percent}%")
        if self._raw_preview_notes is None:
            return

        if self._is_playing:
            self._pause_playback()
        self._playback_samples = None
        self._preview_notes = transform_notes(
            self._raw_preview_notes,
            velocity_shift=velocity_shift,
            dynamics_percent=dynamics_percent,
        )
        self._update_playback_time()
        self._render_preview(self._preview_notes)
        self._set_playback_controls()

    def _reset_transform(self, _event: object | None = None) -> None:
        del _event
        self.velocity_shift.set(self._DEFAULT_VELOCITY_SHIFT)
        self.dynamics_percent.set(self._DEFAULT_DYNAMICS_PERCENT)
        self._on_transform_change("")

    def _set_playback_controls(self) -> None:
        has_notes = bool(self._preview_notes)
        self.playback_button.configure(
            text="Pause" if self._is_playing else "Play",
            state="normal" if has_notes else "disabled",
        )
        state = "normal" if has_notes else "disabled"
        self.seek_scale.configure(state=state)
        self.sound_control.configure(
            state="readonly" if has_notes else "disabled"
        )

    def _reset_playback(self) -> None:
        self._cancel_playback_poll()
        stream = self._playback_stream
        if stream is not None:
            try:
                if stream.active:
                    stream.stop()
            except sd.PortAudioError as error:
                self._append_log(f"Could not stop audio playback: {error}")
            try:
                stream.close()
            except sd.PortAudioError as error:
                self._append_log(f"Could not close audio playback: {error}")
        self._playback_stream = None
        self._playback_samples = None
        self._playback_duration = 0.0
        self._playback_cursor = 0
        self._is_playing = False
        self._resume_after_seek = False
        self._midi_output_events = []
        self._midi_output_times = []
        self._midi_event_index = 0
        self._reset_midi_output()
        self.playback_position.set(0.0)
        self.seek_scale.configure(to=1.0)
        self.playback_time.set("0:00 / 0:00")
        self._set_playback_controls()

    def _prepare_playback(self) -> None:
        if self._playback_samples is not None:
            return
        if not self._preview_notes:
            raise ValueError("Analyze audio with detected notes before playback.")

        if self._playback_duration <= 0:
            if self.input_path is not None:
                self._playback_duration = get_audio_duration(self.input_path)
            else:
                self._playback_duration = max(
                    end
                    for intervals in self._preview_notes.values()
                    for _, end, _ in intervals
                )
        self._playback_samples = synthesize_preview_audio(
            self._preview_notes,
            self._playback_duration,
            self.sound_preset.get(),
        )
        self.seek_scale.configure(to=self._playback_duration)
        self._playback_cursor = min(
            round(self.playback_position.get() * PLAYBACK_SAMPLE_RATE),
            len(self._playback_samples),
        )
        self._midi_output_events = _build_timed_midi_events(self._preview_notes)
        self._midi_output_times = [item[0] for item in self._midi_output_events]

    def _start_playback(self) -> None:
        if self._is_playing:
            return
        try:
            self._prepare_playback()
            if self._playback_samples is None:
                return
            if self._playback_cursor >= len(self._playback_samples):
                self._playback_cursor = 0
                self.playback_position.set(0.0)
            self._open_selected_midi_output()
            current_time = self._playback_cursor / PLAYBACK_SAMPLE_RATE
            self._midi_event_index = bisect.bisect_left(
                self._midi_output_times, current_time
            )
            if self._playback_stream is None:
                self._playback_status_reported = False
                self._playback_stream = sd.OutputStream(
                    samplerate=PLAYBACK_SAMPLE_RATE,
                    channels=1,
                    dtype="float32",
                    callback=self._audio_callback,
                    blocksize=512,
                )
            self._playback_stream.start()
        except (OSError, RuntimeError, ValueError, sd.PortAudioError) as error:
            self._append_log(f"Audio playback failed: {error}")
            messagebox.showerror("Could not play MIDI preview", str(error))
            self._set_playback_controls()
            return

        self._is_playing = True
        self._set_playback_controls()
        self._schedule_playback_poll()

    def _toggle_playback(self) -> None:
        if self._is_playing:
            self._pause_playback()
        else:
            self._start_playback()

    def _audio_callback(
        self,
        output: np.ndarray,
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        del time_info
        if status and not self._playback_status_reported:
            self._playback_status_reported = True
            self.results.put(GuiEvent(log=f"Audio playback status: {status}"))

        samples = self._playback_samples
        output.fill(0)
        if samples is None:
            raise sd.CallbackStop

        start = self._playback_cursor
        end = min(start + frames, len(samples))
        if end > start:
            output[: end - start, 0] = samples[start:end]
        self._playback_cursor = end
        if end >= len(samples):
            raise sd.CallbackStop

    def _pause_playback(self) -> None:
        stream = self._playback_stream
        if stream is not None and stream.active:
            try:
                stream.stop()
            except sd.PortAudioError as error:
                self._append_log(f"Could not pause audio playback: {error}")
                messagebox.showerror("Could not pause playback", str(error))
                return
        self._is_playing = False
        self._reset_midi_output()
        self._cancel_playback_poll()
        if self._playback_samples is not None:
            self.playback_position.set(
                self._playback_cursor / PLAYBACK_SAMPLE_RATE
            )
        self._update_playback_time()
        self._set_playback_controls()

    def _schedule_playback_poll(self) -> None:
        if self._playback_after_id is None:
            interval_ms = 15 if self._midi_output_port is not None else 40
            self._playback_after_id = self.root.after(
                interval_ms, self._update_playback_position
            )

    def _update_playback_position(self) -> None:
        self._playback_after_id = None
        if not self._is_playing:
            return
        current_time = self._playback_cursor / PLAYBACK_SAMPLE_RATE
        self._flush_midi_output_events(current_time)
        self.playback_position.set(current_time)
        self._update_playback_time()
        samples = self._playback_samples
        reached_end = (
            samples is not None and self._playback_cursor >= len(samples)
        )
        if (
            reached_end
            or self._playback_stream is None
            or not self._playback_stream.active
        ):
            self._is_playing = False
            self._reset_midi_output()
            if samples is not None:
                self._playback_cursor = len(samples)
                self.playback_position.set(self._playback_duration)
            self._update_playback_time()
            self._set_playback_controls()
            return
        self._schedule_playback_poll()

    def _cancel_playback_poll(self) -> None:
        if self._playback_after_id is not None:
            self.root.after_cancel(self._playback_after_id)
            self._playback_after_id = None

    def _update_playback_time(self) -> None:
        position = self.playback_position.get()
        self.playback_time.set(
            f"{self._format_playback_time(position)} / "
            f"{self._format_playback_time(self._playback_duration)}"
        )
        self._update_playhead_visual()

    def _build_preview_canvas(
        self,
        parent: ttk.Frame,
        *,
        on_configure: Callable[..., None],
        vertical_scroll: bool = True,
    ) -> tk.Canvas:
        canvas = tk.Canvas(
            parent,
            background="#101923",
            highlightthickness=0,
            height=250,
        )
        canvas.grid(row=0, column=0, sticky="nsew")
        x_scroll = ttk.Scrollbar(
            parent, orient="horizontal", command=canvas.xview
        )
        x_scroll.grid(row=1, column=0, sticky="ew")
        canvas.configure(xscrollcommand=x_scroll.set)
        if vertical_scroll:
            y_scroll = ttk.Scrollbar(
                parent, orient="vertical", command=canvas.yview
            )
            y_scroll.grid(row=0, column=1, sticky="ns")
            canvas.configure(yscrollcommand=y_scroll.set)
        canvas.bind("<Configure>", on_configure)
        canvas.bind("<MouseWheel>", self._on_preview_mousewheel)
        canvas.bind("<ButtonPress-2>", self._start_preview_pan)
        canvas.bind("<B2-Motion>", self._drag_preview_pan)
        canvas.bind("<ButtonRelease-2>", self._end_preview_pan)
        return canvas

    def _update_playhead_visual(self) -> None:
        if (
            not self._preview_notes
            or self._preview_timeline_duration <= 0
        ):
            return

        position = min(
            max(self.playback_position.get(), 0.0),
            self._preview_timeline_duration,
        )
        self._playhead_item = self._sync_canvas_playhead(
            self.preview_canvas,
            self._playhead_item,
            self._preview_plot_size,
            position,
        )
        if hasattr(self, "velocity_canvas"):
            self._velocity_playhead_item = self._sync_canvas_playhead(
                self.velocity_canvas,
                self._velocity_playhead_item,
                self._velocity_plot_size,
                position,
            )

    def _sync_canvas_playhead(
        self,
        canvas: tk.Canvas,
        item_id: int | None,
        plot_size: tuple[float, float],
        position: float,
    ) -> int:
        plot_width, plot_height = plot_size
        x = (
            self._PREVIEW_LEFT_MARGIN
            + position / self._preview_timeline_duration * plot_width
        )
        coordinates = (
            x,
            self._PREVIEW_TOP_MARGIN,
            x,
            self._PREVIEW_TOP_MARGIN + plot_height,
        )
        if item_id is None:
            return canvas.create_line(
                *coordinates,
                fill="#ffffff",
                width=2,
                tags=("playhead",),
            )
        canvas.coords(item_id, *coordinates)
        return item_id

    @staticmethod
    def _format_playback_time(seconds: float) -> str:
        total_seconds = max(0, int(seconds))
        minutes, remaining_seconds = divmod(total_seconds, 60)
        return f"{minutes}:{remaining_seconds:02d}"

    def _on_seek_start(self, _event: tk.Event) -> None:
        del _event
        self._resume_after_seek = self._is_playing
        if self._is_playing:
            self._pause_playback()

    def _on_seek_changed(self, value: str) -> None:
        try:
            position = float(value)
        except ValueError:
            return
        self.playback_position.set(position)
        if not self._is_playing and self._playback_samples is not None:
            self._playback_cursor = min(
                round(position * PLAYBACK_SAMPLE_RATE),
                len(self._playback_samples),
            )
        self._update_playback_time()

    def _on_seek_end(self, event: tk.Event) -> None:
        width = max(self.seek_scale.winfo_width() - 1, 1)
        fraction = min(max(event.x / width, 0.0), 1.0)
        position = fraction * self._playback_duration
        self.seek_scale.set(position)
        self._on_seek_changed(str(position))
        should_resume = self._resume_after_seek
        self._resume_after_seek = False
        if should_resume:
            self._start_playback()

    def _on_sound_preset_change(self, _event: tk.Event) -> None:
        del _event
        was_playing = self._is_playing
        if was_playing:
            self._pause_playback()
        self._playback_samples = None
        if was_playing:
            self._start_playback()

    def _refresh_midi_outputs(self) -> None:
        names = get_midi_output_names()
        values = ("None", *names)
        self.midi_output_control.configure(values=values)
        if self.midi_output_var.get() not in values:
            self.midi_output_var.set("None")
            self._close_midi_output()

    def _on_midi_output_change(self, _event: tk.Event) -> None:
        del _event
        self._close_midi_output()
        if self._is_playing:
            self._open_selected_midi_output()
            current_time = self._playback_cursor / PLAYBACK_SAMPLE_RATE
            self._midi_event_index = bisect.bisect_left(
                self._midi_output_times, current_time
            )

    def _open_selected_midi_output(self) -> None:
        port_name = self.midi_output_var.get()
        if port_name == "None":
            self._close_midi_output()
            return
        if (
            self._midi_output_port is not None
            and getattr(self._midi_output_port, "name", None) == port_name
        ):
            return
        self._close_midi_output()
        self._midi_output_port = open_midi_output(port_name)

    def _flush_midi_output_events(self, current_time: float) -> None:
        port = getattr(self, "_midi_output_port", None)
        if port is None:
            return
        events = self._midi_output_events
        index = self._midi_event_index
        while index < len(events) and events[index][0] <= current_time:
            port.send(events[index][2])
            index += 1
        self._midi_event_index = index

    def _reset_midi_output(self) -> None:
        port = getattr(self, "_midi_output_port", None)
        if port is None:
            return
        reset_fn = getattr(port, "reset", None)
        if callable(reset_fn):
            reset_fn()
            return
        for channel in range(16):
            port.send(mido.Message("control_change", channel=channel, control=123, value=0))

    def _close_midi_output(self) -> None:
        port = getattr(self, "_midi_output_port", None)
        if port is None:
            return
        self._midi_output_port = None
        try:
            self._reset_midi_output_port(port)
            port.close()
        except Exception:
            pass

    @staticmethod
    def _reset_midi_output_port(port: Any) -> None:
        reset_fn = getattr(port, "reset", None)
        if callable(reset_fn):
            reset_fn()

    def _close_window(self) -> None:
        self._reset_playback()
        self._close_midi_output()
        self._preview_render_request_id += 1
        self._velocity_render_request_id += 1
        if self._preview_render_future is not None:
            self._preview_render_future.cancel()
        if self._velocity_render_future is not None:
            self._velocity_render_future.cancel()
        self._preview_render_executor.shutdown(
            wait=False, cancel_futures=True
        )
        self.root.destroy()

    def _on_preview_resize(self, event: tk.Event) -> None:
        if event.width > 1 and self._preview_notes is not None:
            self._render_preview(self._preview_notes)
        elif event.width > 1:
            self._render_preview(None, self._preview_message)

    def _on_velocity_resize(self, event: tk.Event) -> None:
        if event.width > 1 and self._preview_notes is not None:
            self._render_velocity_preview(self._preview_notes)
        elif event.width > 1:
            self._render_velocity_preview(None, self._preview_message)

    def _on_preview_mousewheel(self, event: tk.Event) -> str:
        if self._preview_notes:
            zoom_factor = 1.2 if event.delta > 0 else 1 / 1.2
            target_canvas = (
                event.widget
                if isinstance(event.widget, tk.Canvas)
                else self.preview_canvas
            )
            self._zoom_preview(
                zoom_factor, event.x, event.y, canvas=target_canvas
            )
        return "break"

    def _zoom_preview(
        self,
        factor: float,
        pointer_x: int,
        pointer_y: int,
        *,
        canvas: tk.Canvas | None = None,
    ) -> None:
        if not self._preview_notes:
            return
        new_zoom = min(8.0, max(1.0, self._preview_zoom * factor))
        if new_zoom == self._preview_zoom:
            return

        target_canvas = canvas or self.preview_canvas
        is_velocity = (
            hasattr(self, "velocity_canvas")
            and target_canvas is self.velocity_canvas
        )
        old_plot_width, old_plot_height = (
            self._velocity_plot_size if is_velocity else self._preview_plot_size
        )
        anchor_x = min(
            1.0,
            max(
                0.0,
                (target_canvas.canvasx(pointer_x) - self._PREVIEW_LEFT_MARGIN)
                / old_plot_width,
            ),
        )
        anchor_y = min(
            1.0,
            max(
                0.0,
                (target_canvas.canvasy(pointer_y) - self._PREVIEW_TOP_MARGIN)
                / old_plot_height,
            ),
        )
        self._preview_zoom = new_zoom
        self._render_preview(self._preview_notes)

        plot_width, plot_height = (
            self._velocity_plot_size if is_velocity else self._preview_plot_size
        )
        content_width, content_height = (
            self._velocity_content_size
            if is_velocity
            else self._preview_content_size
        )
        target_x = self._PREVIEW_LEFT_MARGIN + anchor_x * plot_width - pointer_x
        target_canvas.xview_moveto(max(0.0, target_x / content_width))
        if not is_velocity:
            target_y = (
                self._PREVIEW_TOP_MARGIN + anchor_y * plot_height - pointer_y
            )
            target_canvas.yview_moveto(max(0.0, target_y / content_height))

    def _start_preview_pan(self, event: tk.Event) -> str:
        if isinstance(event.widget, tk.Canvas):
            event.widget.scan_mark(event.x, event.y)
            event.widget.configure(cursor="fleur")
        return "break"

    def _drag_preview_pan(self, event: tk.Event) -> str:
        if isinstance(event.widget, tk.Canvas):
            event.widget.scan_dragto(event.x, event.y, gain=1)
        return "break"

    def _end_preview_pan(self, event: tk.Event) -> None:
        if isinstance(event.widget, tk.Canvas):
            event.widget.configure(cursor="")

    def _render_preview(
        self, notes: Notes | None, message: str | None = None
    ) -> None:
        self._preview_render_request_id += 1
        request_id = self._preview_render_request_id
        if self._preview_render_future is not None:
            self._preview_render_future.cancel()
            self._preview_render_future = None
        canvas = self.preview_canvas
        canvas.delete("all")
        self._preview_photo = None
        self._preview_image_item = None
        self._playhead_item = None
        if notes is None or not notes:
            self._preview_message = message or "No notes detected at these settings."
            self._preview_timeline_duration = 0.0
            canvas.configure(scrollregion=(0, 0, 1, 1))
            canvas.create_text(
                max(canvas.winfo_width() // 2, 1),
                max(canvas.winfo_height() // 2, 1),
                text=self._preview_message,
                fill="#b8c5d1",
                font=("Segoe UI", 11),
            )
            self._preview_plot_size = (1.0, 1.0)
            self._preview_content_size = (1.0, 1.0)
            if notes == {}:
                self.preview_summary.set("No notes detected at current settings.")
            if hasattr(self, "velocity_canvas"):
                self._render_velocity_preview(notes, message)
            return

        self._preview_message = ""
        pitches = sorted(notes)
        pitch_min = max(0, pitches[0] - 2)
        pitch_max = min(127, pitches[-1] + 2)
        left_margin = self._PREVIEW_LEFT_MARGIN
        top_margin = self._PREVIEW_TOP_MARGIN
        bottom_margin = self._PREVIEW_BOTTOM_MARGIN
        duration = max(
            self._preview_timeline_duration, self._playback_duration
        )
        if duration <= 0:
            duration = max(
                (
                    end
                    for intervals in notes.values()
                    for _, end, _ in intervals
                ),
                default=0.0,
            )
        duration = max(duration, 0.1)
        self._preview_timeline_duration = duration
        canvas_width = max(canvas.winfo_width(), 240)
        canvas_height = max(canvas.winfo_height(), 180)
        plot_width = max(canvas_width - left_margin - 12, 1) * self._preview_zoom
        plot_height = max(canvas_height - top_margin - bottom_margin, 1)
        plot_height *= self._preview_zoom
        row_height = plot_height / (pitch_max - pitch_min + 1)
        content_width = left_margin + plot_width + 8
        content_height = top_margin + plot_height + bottom_margin
        self._preview_plot_size = (plot_width, plot_height)
        self._preview_content_size = (content_width, content_height)
        canvas.configure(scrollregion=(0, 0, content_width, content_height))

        for pitch in range(pitch_min, pitch_max + 1):
            y = top_margin + (pitch_max - pitch) * row_height
            color = "#263542" if pitch % 12 == 0 else "#1b2833"
            canvas.create_line(left_margin, y, content_width, y, fill=color)
            if (
                row_height >= 9 and pitch % 2 == 0
            ) or pitch % 12 == 0 or pitch in (pitch_min, pitch_max):
                octave = pitch // 12 - 1
                note_name = ("C", "C#", "D", "D#", "E", "F", "F#", "G",
                             "G#", "A", "A#", "B")[pitch % 12]
                canvas.create_text(
                    left_margin - 8,
                    y + max(row_height, 1) / 2,
                    text=f"{note_name}{octave}",
                    anchor="e",
                    fill="#b8c5d1",
                    font=("Segoe UI", 8),
                )

        self._draw_preview_time_grid(
            canvas,
            duration=duration,
            plot_width=plot_width,
            content_height=content_height,
        )

        note_count = sum(len(intervals) for intervals in notes.values())
        self.preview_summary.set(
            f"{note_count} notes across {len(pitches)} pitches  |  {duration:.1f} s"
        )
        self._queue_preview_raster(
            request_id,
            notes,
            duration=duration,
            plot_width=plot_width,
            plot_height=plot_height,
            row_height=row_height,
            pitch_min=pitch_min,
            pitch_max=pitch_max,
        )
        if hasattr(self, "velocity_canvas"):
            self._render_velocity_preview(notes)
        self._update_playhead_visual()

    def _draw_preview_time_grid(
        self,
        canvas: tk.Canvas,
        *,
        duration: float,
        plot_width: float,
        content_height: float,
    ) -> None:
        left_margin = self._PREVIEW_LEFT_MARGIN
        top_margin = self._PREVIEW_TOP_MARGIN
        bottom_margin = self._PREVIEW_BOTTOM_MARGIN
        tick_seconds = (
            1 if duration <= 20 else 5 if duration <= 120 else
            10 if duration <= 600 else 60
        )
        for second in range(0, int(duration) + 1, tick_seconds):
            x = left_margin + second / duration * plot_width
            canvas.create_line(
                x, top_margin, x, content_height - bottom_margin, fill="#263542"
            )
            canvas.create_text(
                x + 3,
                8,
                text=f"{second}s",
                anchor="nw",
                fill="#b8c5d1",
                font=("Segoe UI", 8),
            )

    def _render_velocity_preview(
        self, notes: Notes | None, message: str | None = None
    ) -> None:
        self._velocity_render_request_id += 1
        request_id = self._velocity_render_request_id
        if self._velocity_render_future is not None:
            self._velocity_render_future.cancel()
            self._velocity_render_future = None
        canvas = self.velocity_canvas
        canvas.delete("all")
        self._velocity_photo = None
        self._velocity_image_item = None
        self._velocity_playhead_item = None
        if notes is None or not notes:
            empty_message = (
                message or self._preview_message or "No notes detected at these settings."
            )
            canvas.configure(scrollregion=(0, 0, 1, 1))
            canvas_width = canvas.winfo_width()
            if canvas_width <= 1 and hasattr(self, "preview_canvas"):
                canvas_width = self.preview_canvas.winfo_width()
            canvas_height = canvas.winfo_height()
            if canvas_height <= 1 and hasattr(self, "preview_canvas"):
                canvas_height = self.preview_canvas.winfo_height()
            canvas.create_text(
                max(canvas_width // 2, 1),
                max(canvas_height // 2, 1),
                text=empty_message,
                fill="#b8c5d1",
                font=("Segoe UI", 11),
            )
            self._velocity_plot_size = (1.0, 1.0)
            self._velocity_content_size = (1.0, 1.0)
            return

        left_margin = self._PREVIEW_LEFT_MARGIN
        top_margin = self._PREVIEW_TOP_MARGIN
        bottom_margin = self._PREVIEW_BOTTOM_MARGIN
        duration = max(
            self._preview_timeline_duration, self._playback_duration
        )
        if duration <= 0:
            duration = max(
                (
                    end
                    for intervals in notes.values()
                    for _, end, _ in intervals
                ),
                default=0.0,
            )
        duration = max(duration, 0.1)

        canvas_width = canvas.winfo_width()
        if canvas_width <= 1 and hasattr(self, "preview_canvas"):
            canvas_width = self.preview_canvas.winfo_width()
        canvas_width = max(canvas_width, 240)
        canvas_height = canvas.winfo_height()
        if canvas_height <= 1 and hasattr(self, "preview_canvas"):
            canvas_height = self.preview_canvas.winfo_height()
        canvas_height = max(canvas_height, 180)

        plot_width = max(canvas_width - left_margin - 12, 1) * self._preview_zoom
        plot_height = max(canvas_height - top_margin - bottom_margin, 1)
        content_width = left_margin + plot_width + 8
        content_height = top_margin + plot_height + bottom_margin
        self._velocity_plot_size = (plot_width, plot_height)
        self._velocity_content_size = (content_width, content_height)
        canvas.configure(scrollregion=(0, 0, content_width, content_height))

        for velocity in (127, 96, 64, 32, 0):
            y = top_margin + (1.0 - velocity / 127.0) * max(plot_height - 1, 1)
            color = "#263542" if velocity in (0, 64, 127) else "#1b2833"
            canvas.create_line(left_margin, y, content_width, y, fill=color)
            canvas.create_text(
                left_margin - 8,
                y,
                text=str(velocity),
                anchor="e",
                fill="#b8c5d1",
                font=("Segoe UI", 8),
            )

        self._draw_preview_time_grid(
            canvas,
            duration=duration,
            plot_width=plot_width,
            content_height=content_height,
        )
        self._queue_velocity_raster(
            request_id,
            notes,
            duration=duration,
            plot_width=plot_width,
            plot_height=plot_height,
        )
        self._update_playhead_visual()

    def _queue_velocity_raster(
        self,
        request_id: int,
        notes: Notes,
        *,
        duration: float,
        plot_width: float,
        plot_height: float,
    ) -> None:
        future = self._preview_render_executor.submit(
            _render_velocity_preview_image,
            notes,
            duration=duration,
            plot_width=plot_width,
            plot_height=plot_height,
        )
        self._velocity_render_future = future
        future.add_done_callback(
            lambda completed: self._on_preview_raster_finished(
                request_id, completed, kind="velocity"
            )
        )

    def _queue_preview_raster(
        self,
        request_id: int,
        notes: Notes,
        *,
        duration: float,
        plot_width: float,
        plot_height: float,
        row_height: float,
        pitch_min: int,
        pitch_max: int,
    ) -> None:
        future = self._preview_render_executor.submit(
            _render_preview_notes_image,
            notes,
            duration=duration,
            plot_width=plot_width,
            plot_height=plot_height,
            row_height=row_height,
            pitch_min=pitch_min,
            pitch_max=pitch_max,
        )
        self._preview_render_future = future
        future.add_done_callback(
            lambda completed: self._on_preview_raster_finished(
                request_id, completed
            )
        )

    def _on_preview_raster_finished(
        self,
        request_id: int,
        future: Future[Image.Image],
        *,
        kind: str = "midi",
    ) -> None:
        try:
            image = future.result()
        except CancelledError:
            return
        except (MemoryError, OSError, RuntimeError, ValueError) as error:
            self._preview_render_results.put(
                PreviewRasterResult(request_id, error=str(error), kind=kind)
            )
            return
        self._preview_render_results.put(
            PreviewRasterResult(request_id, image=image, kind=kind)
        )

    def _apply_preview_raster(self, result: PreviewRasterResult) -> None:
        is_velocity = result.kind == "velocity"
        expected_id = (
            self._velocity_render_request_id
            if is_velocity
            else self._preview_render_request_id
        )
        if result.request_id != expected_id:
            return
        if result.error is not None:
            self.preview_summary.set(f"Preview render failed: {result.error}")
            self._append_log(f"Preview render failed: {result.error}")
            return
        if result.image is None:
            error = "Preview renderer returned no image."
            self.preview_summary.set(error)
            self._append_log(error)
            return

        try:
            photo = ImageTk.PhotoImage(result.image, master=self.root)
        except (MemoryError, OSError, tk.TclError, ValueError) as error:
            self.preview_summary.set(f"Preview render failed: {error}")
            self._append_log(f"Preview render failed: {error}")
            return
        if is_velocity:
            self._velocity_photo = photo
            self._velocity_image_item = self.velocity_canvas.create_image(
                self._PREVIEW_LEFT_MARGIN,
                self._PREVIEW_TOP_MARGIN,
                anchor="nw",
                image=photo,
            )
            self.velocity_canvas.tag_raise(self._velocity_image_item)
            if self._velocity_playhead_item is not None:
                self.velocity_canvas.tag_raise(self._velocity_playhead_item)
            return
        self._preview_photo = photo
        self._preview_image_item = self.preview_canvas.create_image(
            self._PREVIEW_LEFT_MARGIN,
            self._PREVIEW_TOP_MARGIN,
            anchor="nw",
            image=photo,
        )
        self.preview_canvas.tag_raise(self._preview_image_item)
        if self._playhead_item is not None:
            self.preview_canvas.tag_raise(self._playhead_item)

    def _start_conversion(self) -> None:
        if self.input_path is None:
            messagebox.showinfo("Choose audio", "Choose or drop an audio file first.")
            return
        try:
            analysis_settings = self._read_analysis_settings()
        except ValueError as error:
            messagebox.showerror("Invalid analysis settings", str(error))
            return
        if self._preview_notes is not None:
            self._set_busy(True)
            self._save_result(
                self._preview_notes,
                self._playback_duration or None,
            )
            self._set_busy(False)
            return

        input_path = self.input_path
        self._set_busy(True)
        self.progress.set(0.0)
        self.status.set("Analyzing audio...")
        self._append_log(f"Starting analysis of {input_path.name}")
        worker = threading.Thread(
            target=self._analyze_in_background,
            args=(input_path, None, analysis_settings),
            daemon=True,
        )
        worker.start()

    def _analyze_in_background(
        self,
        input_path: Path,
        preview_id: int | None = None,
        analysis_settings: AnalysisSettings = AnalysisSettings(
            N_FFT,
            DEFAULT_HOP_LENGTH_MS,
            15,
            DEFAULT_TILT_DB_PER_OCTAVE,
            0,
            0,
        ),
    ) -> None:
        try:
            if preview_id is None:
                self.results.put(GuiEvent(log="Reading and analyzing audio..."))
                progress_callback = lambda value: self.results.put(
                    GuiEvent(progress=value)
                )
            else:
                progress_callback = None
            duration_seconds = get_audio_duration(input_path)
            notes = analyze_audio(
                input_path,
                n_fft=analysis_settings.n_fft,
                hop_length_ms=analysis_settings.hop_length_ms,
                velocity_low_cut=analysis_settings.velocity_low_cut,
                tilt_db_per_octave=analysis_settings.tilt_db_per_octave,
                audio_low_cut_hz=analysis_settings.audio_low_cut_hz,
                audio_high_cut_hz=analysis_settings.audio_high_cut_hz,
                progress_callback=progress_callback,
            )
            self.results.put(GuiEvent(
                log="Analysis complete." if preview_id is None else None,
                result=(notes, None),
                preview_id=preview_id,
                duration_seconds=duration_seconds,
            ))
        except (OSError, RuntimeError, ValueError) as error:
            self.results.put(
                GuiEvent(
                    log=f"Analysis failed: {error}" if preview_id is None else None,
                    result=(None, str(error)),
                    preview_id=preview_id,
                )
            )

    def _check_results(self) -> None:
        while True:
            try:
                raster_result = self._preview_render_results.get_nowait()
            except queue.Empty:
                break
            self._apply_preview_raster(raster_result)

        while True:
            try:
                event = self.results.get_nowait()
            except queue.Empty:
                break

            if event.preview_id is not None:
                if event.preview_id != self._preview_request_id:
                    continue
                notes, error = event.result or (None, "Analysis returned no result.")
                if error is not None:
                    self._preview_notes = None
                    self._raw_preview_notes = None
                    self.preview_summary.set(f"Preview failed: {error}")
                    self._render_preview(None, "Could not analyze this audio.")
                    self._set_playback_controls()
                    self._set_transform_controls_enabled()
                    if not self._busy:
                        self.status.set("Preview failed")
                elif notes is not None:
                    self._raw_preview_notes = notes
                    self._playback_duration = (
                        event.duration_seconds
                        or max(
                            (
                                end
                                for intervals in notes.values()
                                for _, end, _ in intervals
                            ),
                            default=0.0,
                        )
                    )
                    self.seek_scale.configure(
                        to=max(self._playback_duration, 0.001)
                    )
                    self._set_transform_controls_enabled()
                    velocity_shift = round(self.velocity_shift.get())
                    dynamics_percent = round(self.dynamics_percent.get())
                    self.velocity_shift_label.set(f"{velocity_shift:+d}")
                    self.dynamics_label.set(f"{dynamics_percent}%")
                    self._preview_notes = transform_notes(
                        notes,
                        velocity_shift=velocity_shift,
                        dynamics_percent=dynamics_percent,
                    )
                    self._update_playback_time()
                    self._set_playback_controls()
                    self._render_preview(self._preview_notes)
                    if not self._busy:
                        self.status.set("Preview ready")
                continue

            if event.log is not None:
                self._append_log(event.log)
            if event.progress is not None:
                percent = round(event.progress * 100)
                self.progress.set(percent)
                self.status.set(f"Analyzing audio... {percent}%")
            if event.result is not None:
                notes, error = event.result
                self._set_busy(False)
                if error is not None:
                    self.status.set("Conversion failed")
                    messagebox.showerror("Could not convert audio", error)
                elif notes is not None:
                    transformed_notes = transform_notes(
                        notes,
                        velocity_shift=round(self.velocity_shift.get()),
                        dynamics_percent=round(self.dynamics_percent.get()),
                    )
                    self._save_result(
                        transformed_notes, event.duration_seconds
                    )
        self.root.after(100, self._check_results)

    def _save_result(
        self, notes: Notes, duration_seconds: float | None = None
    ) -> None:
        output_path = filedialog.asksaveasfilename(
            title="Save MIDI file",
            defaultextension=".mid",
            initialfile=f"{self.input_path.stem}.mid" if self.input_path else "output.mid",
            filetypes=[("MIDI files", "*.mid *.midi")],
        )
        if not output_path:
            self.status.set("Save cancelled")
            self._append_log("Save cancelled.")
            return
        self._append_log(f"Saving MIDI to {Path(output_path).name}")
        try:
            if duration_seconds is None and self.input_path is not None:
                duration_seconds = get_audio_duration(self.input_path)
            save_notes_as_midi(
                notes,
                Path(output_path),
                duration_seconds=duration_seconds,
            )
        except (OSError, RuntimeError, ValueError) as error:
            self.status.set("Could not save MIDI")
            self._append_log(f"Could not save MIDI: {error}")
            messagebox.showerror("Could not save MIDI", str(error))
            return
        self.status.set(f"Saved {Path(output_path).name}")
        self._append_log(f"Saved {Path(output_path).name}")
        messagebox.showinfo(
            "Conversion complete", f"Saved MIDI file:\n{output_path}"
        )

    def _append_log(self, message: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", f"{message}\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        state = "disabled" if busy else "normal"
        self.convert_button.configure(state=state)
        self.browse_button.configure(state=state)
        self.fft_control.configure(state="disabled" if busy else "readonly")
        for control in (self.hop_control, self.velocity_control, self.tilt_control):
            control.configure(state="disabled" if busy else "normal")
        for control in (
            self.audio_low_cut_control,
            self.audio_high_cut_control,
        ):
            control.configure(state="disabled" if busy else "normal")
        self._set_transform_controls_enabled()
        self.drop_area.configure(
            text="Analyzing..." if busy else "Drop an audio file here"
        )


def main() -> None:
    root = TkinterDnD.Tk()
    AudioToMidiApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
