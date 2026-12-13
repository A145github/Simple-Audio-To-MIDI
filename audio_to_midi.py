"""Convert audio into MIDI notes using independent FFT-bin amplitudes."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Callable, TypeAlias, cast

import librosa
import mido
import numpy as np
from scipy.signal import butter, sosfiltfilt


SAMPLE_RATE = 22050
N_FFT = 2048
HOP_LENGTH = 512
DEFAULT_HOP_LENGTH_MS = 23
FFT_RESOLUTIONS = (512, 1024, 2048, 4096, 8192, 16384, 32768)
TILT_PIVOT_HZ = 1000.0
DEFAULT_TILT_DB_PER_OCTAVE = 0
MIN_TILT_DB_PER_OCTAVE = -24.0
MAX_TILT_DB_PER_OCTAVE = 24.0
MIN_VELOCITY = 1
MAX_VELOCITY = 127
TICKS_PER_BEAT = 480
TEMPO_MICROSECONDS_PER_BEAT = 500_000

NoteEvent: TypeAlias = tuple[float, float, int]
Notes: TypeAlias = dict[int, list[NoteEvent]]
ProgressCallback: TypeAlias = Callable[[float], None]


def validate_audio_filter_cutoffs(
    low_cut_hz: int,
    high_cut_hz: int,
    *,
    sample_rate: int = SAMPLE_RATE,
) -> None:
    if sample_rate <= 0:
        raise ValueError("Audio sample rate must be greater than zero.")
    max_cutoff_hz = sample_rate // 2 - 1
    if not 0 <= low_cut_hz <= max_cutoff_hz:
        raise ValueError(
            f"Audio low cut must be between 0 and {max_cutoff_hz} Hz."
        )
    if not 0 <= high_cut_hz <= max_cutoff_hz:
        raise ValueError(
            f"Audio high cut must be between 0 and {max_cutoff_hz} Hz."
        )
    if low_cut_hz and high_cut_hz and low_cut_hz >= high_cut_hz:
        raise ValueError("Audio low cut must be lower than audio high cut.")


def _apply_audio_cut_filters(
    samples: np.ndarray,
    sample_rate: int,
    low_cut_hz: int,
    high_cut_hz: int,
) -> np.ndarray:
    validate_audio_filter_cutoffs(
        low_cut_hz, high_cut_hz, sample_rate=sample_rate
    )
    if (not low_cut_hz and not high_cut_hz) or samples.size == 0:
        return samples

    if low_cut_hz and high_cut_hz:
        cutoff: float | tuple[float, float] = (
            float(low_cut_hz),
            float(high_cut_hz),
        )
        filter_type = "bandpass"
    elif low_cut_hz:
        cutoff = float(low_cut_hz)
        filter_type = "highpass"
    else:
        cutoff = float(high_cut_hz)
        filter_type = "lowpass"

    second_order_sections = cast(
        np.ndarray,
        butter(4, cutoff, btype=filter_type, fs=sample_rate, output="sos"),
    )
    padding_length = min(
        3 * (2 * len(second_order_sections) + 1), samples.size - 1
    )
    return sosfiltfilt(
        second_order_sections, samples, padlen=padding_length
    )


def _validate_settings(
    n_fft: int,
    hop_length_ms: float,
    velocity_low_cut: int,
    tilt_db_per_octave: float,
) -> int:
    if n_fft not in FFT_RESOLUTIONS:
        raise ValueError(f"FFT resolution must be one of {FFT_RESOLUTIONS}.")
    if not math.isfinite(hop_length_ms) or hop_length_ms <= 0:
        raise ValueError("Hop length must be a finite number greater than zero.")
    if not MIN_VELOCITY <= velocity_low_cut <= MAX_VELOCITY:
        raise ValueError("MIDI velocity low cut must be between 1 and 127.")
    if (
        not math.isfinite(tilt_db_per_octave)
        or not MIN_TILT_DB_PER_OCTAVE
        <= tilt_db_per_octave
        <= MAX_TILT_DB_PER_OCTAVE
    ):
        raise ValueError(
            "Tilt must be between "
            f"{MIN_TILT_DB_PER_OCTAVE:g} and {MAX_TILT_DB_PER_OCTAVE:g} dB/octave."
        )
    return max(1, int(hop_length_ms * SAMPLE_RATE / 1000 + 0.5))


def detect_notes(
    samples: np.ndarray,
    sample_rate: int,
    *,
    n_fft: int = N_FFT,
    hop_length_ms: float = DEFAULT_HOP_LENGTH_MS,
    velocity_low_cut: int = 15,
    tilt_db_per_octave: float = DEFAULT_TILT_DB_PER_OCTAVE,
    progress_callback: ProgressCallback | None = None,
) -> Notes:
    """Map every loud-enough FFT bin directly to a MIDI key and velocity."""
    if samples.ndim != 1:
        raise ValueError("Audio samples must be mono.")
    if samples.size == 0:
        raise ValueError("The audio file contains no samples.")
    if sample_rate <= 0:
        raise ValueError("Sample rate must be greater than zero.")
    if not np.isfinite(samples).all():
        raise ValueError("Audio contains non-finite sample values.")

    hop_samples = _validate_settings(
        n_fft, hop_length_ms, velocity_low_cut, tilt_db_per_octave
    )
    samples = samples.astype(np.float32, copy=False)
    if sample_rate != SAMPLE_RATE:
        samples = librosa.resample(
            samples, orig_sr=sample_rate, target_sr=SAMPLE_RATE
        )

    spectrum = np.abs(
        librosa.stft(
            samples,
            n_fft=n_fft,
            hop_length=hop_samples,
            window="hann",
            center=True,
        )
    )
    window_sum = float(
        np.sum(librosa.filters.get_window("hann", n_fft, fftbins=True))
    )
    amplitudes = spectrum / max(window_sum / 2, np.finfo(np.float32).tiny)
    frequencies = np.fft.rfftfreq(n_fft, d=1 / SAMPLE_RATE)
    positive_bins = np.flatnonzero(frequencies > 0)
    bin_frequencies = frequencies[positive_bins]
    midi_values = 69 + 12 * np.log2(bin_frequencies / 440.0)
    bin_notes = np.rint(midi_values).astype(np.int16)
    valid_bins = (bin_notes >= 0) & (bin_notes <= 127)
    positive_bins = positive_bins[valid_bins]
    bin_frequencies = bin_frequencies[valid_bins]
    bin_notes = bin_notes[valid_bins]
    tilt_gain = np.power(
        10.0,
        tilt_db_per_octave
        * np.log2(bin_frequencies / TILT_PIVOT_HZ)
        / 20.0,
    )

    frame_count = spectrum.shape[1]
    hop_seconds = hop_samples / SAMPLE_RATE
    duration = samples.size / SAMPLE_RATE
    active: dict[int, tuple[float, int]] = {}
    notes: Notes = {}

    def close_note(note: int, end: float) -> None:
        start, velocity = active.pop(note)
        notes.setdefault(note, []).append((start, max(start, end), velocity))

    if progress_callback is not None:
        progress_callback(0.0)
    progress_interval = max(1, (frame_count + 99) // 100)

    processed_frames = 0
    for frame_index in range(frame_count):
        frame_time = frame_index * hop_seconds
        if frame_time >= duration:
            break

        frame_amplitudes = amplitudes[positive_bins, frame_index] * tilt_gain
        frame_velocities = np.rint(
            np.clip(frame_amplitudes, 0.0, 1.0) * MAX_VELOCITY
        ).astype(np.int16)
        loud_bins = frame_velocities >= velocity_low_cut
        frame_notes: dict[int, int] = {}
        for note, velocity in zip(bin_notes[loud_bins], frame_velocities[loud_bins]):
            note_number = int(note)
            frame_notes[note_number] = max(
                frame_notes.get(note_number, MIN_VELOCITY), int(velocity)
            )

        for note in tuple(active):
            if note not in frame_notes:
                close_note(note, frame_time)

        for note, velocity in frame_notes.items():
            if note not in active:
                active[note] = (frame_time, velocity)

        completed_frames = frame_index + 1
        processed_frames = completed_frames
        if progress_callback is not None and (
            completed_frames % progress_interval == 0
            or completed_frames == frame_count
        ):
            progress_callback(min(completed_frames / frame_count, 1.0))

    for note in tuple(active):
        close_note(note, duration)

    if progress_callback is not None and processed_frames < frame_count:
        progress_callback(1.0)
    return notes


def transform_notes(
    notes: Notes,
    *,
    velocity_shift: int = 0,
    dynamics_percent: float = 100.0,
) -> Notes:
    """Adjust overall velocity and dynamic contrast without changing note timing."""
    if not -127 <= velocity_shift <= 127:
        raise ValueError("Velocity shift must be between -127 and 127.")
    if (
        not math.isfinite(dynamics_percent)
        or not 0 <= dynamics_percent <= 200
    ):
        raise ValueError("Dynamics percent must be between 0 and 200.")

    velocities = [
        velocity
        for intervals in notes.values()
        for _, _, velocity in intervals
    ]
    if not velocities:
        return {}

    average_velocity = sum(velocities) / len(velocities)
    dynamics_factor = dynamics_percent / 100
    transformed: Notes = {}
    for note, intervals in notes.items():
        transformed[note] = [
            (
                start,
                end,
                min(
                    MAX_VELOCITY,
                    max(
                        MIN_VELOCITY,
                        round(
                            average_velocity
                            + (velocity - average_velocity) * dynamics_factor
                            + velocity_shift
                        ),
                    ),
                ),
            )
            for start, end, velocity in intervals
        ]
    return transformed


def convert_audio_to_midi(
    input_path: Path,
    output_path: Path,
    *,
    n_fft: int = N_FFT,
    hop_length_ms: float = DEFAULT_HOP_LENGTH_MS,
    velocity_low_cut: int = 15,
    tilt_db_per_octave: float = DEFAULT_TILT_DB_PER_OCTAVE,
    audio_low_cut_hz: int = 0,
    audio_high_cut_hz: int = 0,
    velocity_shift: int = 0,
    dynamics_percent: float = 100.0,
) -> None:
    duration_seconds = get_audio_duration(input_path)
    notes = analyze_audio(
        input_path,
        n_fft=n_fft,
        hop_length_ms=hop_length_ms,
        velocity_low_cut=velocity_low_cut,
        tilt_db_per_octave=tilt_db_per_octave,
        audio_low_cut_hz=audio_low_cut_hz,
        audio_high_cut_hz=audio_high_cut_hz,
    )
    notes = transform_notes(
        notes,
        velocity_shift=velocity_shift,
        dynamics_percent=dynamics_percent,
    )
    save_notes_as_midi(
        notes, output_path, duration_seconds=duration_seconds
    )


def analyze_audio(
    input_path: Path,
    *,
    n_fft: int = N_FFT,
    hop_length_ms: float = DEFAULT_HOP_LENGTH_MS,
    velocity_low_cut: int = 15,
    tilt_db_per_octave: float = DEFAULT_TILT_DB_PER_OCTAVE,
    audio_low_cut_hz: int = 0,
    audio_high_cut_hz: int = 0,
    progress_callback: ProgressCallback | None = None,
) -> Notes:
    validate_audio_filter_cutoffs(
        audio_low_cut_hz, audio_high_cut_hz
    )
    samples, sample_rate = librosa.load(
        input_path, sr=SAMPLE_RATE, mono=True
    )
    samples = _apply_audio_cut_filters(
        samples,
        int(sample_rate),
        audio_low_cut_hz,
        audio_high_cut_hz,
    )
    return detect_notes(
        samples,
        int(sample_rate),
        n_fft=n_fft,
        hop_length_ms=hop_length_ms,
        velocity_low_cut=velocity_low_cut,
        tilt_db_per_octave=tilt_db_per_octave,
        progress_callback=progress_callback,
    )


def get_audio_duration(input_path: Path) -> float:
    """Return the source file duration in seconds."""
    duration = float(librosa.get_duration(path=input_path))
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("Audio duration must be a finite non-negative value.")
    return duration


def save_notes_as_midi(
    notes: Notes,
    output_path: Path,
    *,
    duration_seconds: float | None = None,
) -> None:
    if duration_seconds is not None and (
        not math.isfinite(duration_seconds) or duration_seconds < 0
    ):
        raise ValueError("MIDI duration must be a finite non-negative value.")

    midi_file = mido.MidiFile(ticks_per_beat=TICKS_PER_BEAT)
    track = mido.MidiTrack()
    midi_file.tracks.append(track)
    track.append(
        mido.MetaMessage(
            "set_tempo", tempo=TEMPO_MICROSECONDS_PER_BEAT, time=0
        )
    )

    events: list[tuple[float, int, int, int]] = []
    for note, intervals in notes.items():
        for start, end, velocity in intervals:
            events.append((start, 1, note, velocity))
            events.append((end, 0, note, 0))
    events.sort()

    previous_tick = 0
    ticks_per_second = (
        TICKS_PER_BEAT * 1_000_000 / TEMPO_MICROSECONDS_PER_BEAT
    )
    for time_seconds, is_on, note, velocity in events:
        tick = round(time_seconds * ticks_per_second)
        track.append(
            mido.Message(
                "note_on" if is_on else "note_off",
                note=note,
                velocity=velocity,
                time=max(0, tick - previous_tick),
            )
        )
        previous_tick = tick
    final_event_time = max(
        (time_seconds for time_seconds, _, _, _ in events),
        default=0.0,
    )
    final_time = max(final_event_time, duration_seconds or 0.0)
    final_tick = round(final_time * ticks_per_second)
    track.append(
        mido.MetaMessage(
            "end_of_track",
            time=max(0, final_tick - previous_tick),
        )
    )
    midi_file.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert audio to MIDI from raw FFT-bin amplitudes."
    )
    parser.add_argument("input", type=Path, help="Input audio file")
    parser.add_argument("output", type=Path, help="Output MIDI file")
    parser.add_argument(
        "--fft-resolution",
        type=int,
        choices=FFT_RESOLUTIONS,
        default=N_FFT,
        help="FFT size (default: %(default)s)",
    )
    parser.add_argument(
        "--hop-length-ms",
        type=float,
        default=DEFAULT_HOP_LENGTH_MS,
        help="FFT hop length in milliseconds (default: %(default).2f)",
    )
    parser.add_argument(
        "--velocity-low-cut",
        type=int,
        default=15,
        help="Discard generated notes below this MIDI velocity (1-127)",
    )
    parser.add_argument(
        "--audio-low-cut-hz",
        type=int,
        default=0,
        help="High-pass audio below this frequency in Hz (0 disables it)",
    )
    parser.add_argument(
        "--audio-high-cut-hz",
        type=int,
        default=0,
        help="Low-pass audio above this frequency in Hz (0 disables it)",
    )
    parser.add_argument(
        "--tilt-db-per-octave",
        type=float,
        default=DEFAULT_TILT_DB_PER_OCTAVE,
        help=(
            "Spectral tilt in dB/octave; positive values boost frequencies "
            f"above {TILT_PIVOT_HZ:g} Hz (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--velocity-shift",
        type=int,
        default=0,
        help="Add this many MIDI velocity points to every note (-127 to 127)",
    )
    parser.add_argument(
        "--dynamics-percent",
        type=float,
        default=100.0,
        help="Dynamic contrast around the mean velocity (0-200%%)",
    )
    args = parser.parse_args()

    try:
        convert_audio_to_midi(
            args.input,
            args.output,
            n_fft=args.fft_resolution,
            hop_length_ms=args.hop_length_ms,
            velocity_low_cut=args.velocity_low_cut,
            tilt_db_per_octave=args.tilt_db_per_octave,
            audio_low_cut_hz=args.audio_low_cut_hz,
            audio_high_cut_hz=args.audio_high_cut_hz,
            velocity_shift=args.velocity_shift,
            dynamics_percent=args.dynamics_percent,
        )
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))

    print("Wrote MIDI:", args.output)


if __name__ == "__main__":
    main()
