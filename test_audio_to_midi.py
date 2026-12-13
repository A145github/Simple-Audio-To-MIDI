import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import librosa
import mido
import numpy as np
import soundfile as sf

from audio_to_midi import (
    DEFAULT_HOP_LENGTH_MS,
    DEFAULT_TILT_DB_PER_OCTAVE,
    FFT_RESOLUTIONS,
    HOP_LENGTH,
    MAX_VELOCITY,
    N_FFT,
    SAMPLE_RATE,
    _apply_audio_cut_filters,
    analyze_audio,
    convert_audio_to_midi,
    detect_notes,
    save_notes_as_midi,
    transform_notes,
    validate_audio_filter_cutoffs,
)
from audio_to_midi_gui import (
    AudioToMidiApp,
    PLAYBACK_SAMPLE_RATE,
    _build_timed_midi_events,
    _preview_lod_spans,
    _render_preview_notes_image,
    _render_velocity_preview_image,
    get_midi_output_names,
    synthesize_preview_audio,
)


def _spectrum_with_amplitudes(
    levels: dict[int, list[float]], n_fft: int = N_FFT
) -> np.ndarray:
    frame_count = len(next(iter(levels.values())))
    spectrum = np.zeros((n_fft // 2 + 1, frame_count), dtype=np.complex128)
    window_sum = np.sum(librosa.filters.get_window("hann", n_fft, fftbins=True))
    for bin_index, frame_levels in levels.items():
        spectrum[bin_index] = np.asarray(frame_levels) * window_sum / 2
    return spectrum


def _midi_note_for_bin(bin_index: int, n_fft: int = N_FFT) -> int:
    frequency = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=n_fft)[bin_index]
    return int(np.rint(librosa.hz_to_midi(frequency)))


class AudioFilterTests(unittest.TestCase):
    def test_low_and_high_cut_filters_attenuate_frequencies_outside_band(self) -> None:
        times = np.arange(SAMPLE_RATE) / SAMPLE_RATE
        samples = (
            np.sin(2 * np.pi * 100 * times)
            + np.sin(2 * np.pi * 300 * times)
            + np.sin(2 * np.pi * 10_000 * times)
        )
        original_spectrum = np.abs(np.fft.rfft(samples))

        high_passed = _apply_audio_cut_filters(
            samples, SAMPLE_RATE, 1000, 0
        )
        low_passed = _apply_audio_cut_filters(
            samples, SAMPLE_RATE, 0, 1000
        )
        band_passed = _apply_audio_cut_filters(
            samples, SAMPLE_RATE, 200, 500
        )
        unfiltered = _apply_audio_cut_filters(samples, SAMPLE_RATE, 0, 0)

        high_pass_spectrum = np.abs(np.fft.rfft(high_passed))
        low_pass_spectrum = np.abs(np.fft.rfft(low_passed))
        band_pass_spectrum = np.abs(np.fft.rfft(band_passed))
        self.assertLess(high_pass_spectrum[100] / original_spectrum[100], 0.01)
        self.assertGreater(
            high_pass_spectrum[10_000] / original_spectrum[10_000], 0.9
        )
        self.assertGreater(low_pass_spectrum[100] / original_spectrum[100], 0.9)
        self.assertLess(low_pass_spectrum[10_000] / original_spectrum[10_000], 0.01)
        self.assertLess(band_pass_spectrum[100] / original_spectrum[100], 0.01)
        self.assertGreater(band_pass_spectrum[300] / original_spectrum[300], 0.9)
        self.assertLess(
            band_pass_spectrum[10_000] / original_spectrum[10_000], 0.01
        )
        self.assertIs(unfiltered, samples)

    def test_filter_cutoffs_are_validated_before_audio_loading(self) -> None:
        with (
            patch("audio_to_midi.librosa.load") as load,
            self.assertRaisesRegex(ValueError, "lower than"),
        ):
            analyze_audio(
                Path("input.wav"),
                audio_low_cut_hz=2000,
                audio_high_cut_hz=1000,
            )

        load.assert_not_called()
        with self.assertRaisesRegex(ValueError, "between"):
            validate_audio_filter_cutoffs(SAMPLE_RATE // 2, 0)

    def test_analyze_audio_filters_samples_before_note_detection(self) -> None:
        times = np.arange(SAMPLE_RATE // 10) / SAMPLE_RATE
        samples = np.sin(2 * np.pi * 100 * times).astype(np.float32)
        expected = _apply_audio_cut_filters(
            samples, SAMPLE_RATE, 1000, 0
        )
        with (
            patch(
                "audio_to_midi.librosa.load",
                return_value=(samples, SAMPLE_RATE),
            ),
            patch("audio_to_midi.detect_notes", return_value={}) as detect,
        ):
            analyze_audio(
                Path("input.wav"),
                audio_low_cut_hz=1000,
            )

        np.testing.assert_allclose(detect.call_args.args[0], expected)


class AudioBrowseTests(unittest.TestCase):
    def test_browse_accepts_mp3_files(self) -> None:
        app = AudioToMidiApp.__new__(AudioToMidiApp)
        app._set_input = Mock()
        with patch(
            "audio_to_midi_gui.filedialog.askopenfilename",
            return_value="track.mp3",
        ) as browse:
            app._browse()

        audio_file_filter = browse.call_args.kwargs["filetypes"][0][1]
        self.assertIn("*.mp3", audio_file_filter.lower())
        app._set_input.assert_called_once_with(Path("track.mp3"))


class DetectNotesTests(unittest.TestCase):
    def test_real_stft_detects_a_tone_and_retains_its_velocity(self) -> None:
        times = np.arange(SAMPLE_RATE // 5) / SAMPLE_RATE
        samples = 0.5 * np.sin(2 * np.pi * 440.0 * times)

        notes = detect_notes(samples, SAMPLE_RATE)

        self.assertIn(69, notes)
        self.assertTrue(
            all(
                1 <= velocity <= MAX_VELOCITY
                for intervals in notes.values()
                for _, _, velocity in intervals
            )
        )

    def test_requested_analysis_defaults_and_8192_resolution(self) -> None:
        self.assertIn(N_FFT, FFT_RESOLUTIONS)
        self.assertGreater(DEFAULT_HOP_LENGTH_MS, 0)
        self.assertTrue(-24 <= DEFAULT_TILT_DB_PER_OCTAVE <= 24)
        self.assertIn(8192, FFT_RESOLUTIONS)

        with patch(
            "audio_to_midi.librosa.stft",
            return_value=_spectrum_with_amplitudes(
                {164: [0.5]}, n_fft=8192
            ),
        ) as stft:
            detect_notes(
                np.ones(1000),
                SAMPLE_RATE,
                n_fft=8192,
                velocity_low_cut=1,
            )

        self.assertEqual(stft.call_args.kwargs["n_fft"], 8192)

    def test_fft_bins_are_mapped_independently_without_top_bin_pruning(self) -> None:
        n_fft = 4096
        bin_indices = [12, 17, 24, 31, 39, 48, 58, 69, 81, 94, 108, 123, 139, 156]
        spectrum = _spectrum_with_amplitudes(
            {index: [0.5] for index in bin_indices}, n_fft=n_fft
        )
        with patch("audio_to_midi.librosa.stft", return_value=spectrum):
            notes = detect_notes(
                np.ones(1000),
                SAMPLE_RATE,
                n_fft=n_fft,
                velocity_low_cut=1,
            )

        self.assertGreater(len(notes), 12)
        expected = {
            int(
                np.rint(
                    librosa.hz_to_midi(
                        librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=n_fft)[index]
                    )
                )
            )
            for index in bin_indices
        }
        self.assertEqual(set(notes), expected)

    def test_hop_and_fft_settings_control_the_stft(self) -> None:
        n_fft = 1024
        spectrum = _spectrum_with_amplitudes(
            {20: [0.5, 0.5]}, n_fft=n_fft
        )
        with patch("audio_to_midi.librosa.stft", return_value=spectrum) as stft:
            detect_notes(
                np.ones(1000),
                SAMPLE_RATE,
                n_fft=n_fft,
                hop_length_ms=10,
                velocity_low_cut=15,
            )

        self.assertEqual(stft.call_args.kwargs["n_fft"], n_fft)
        self.assertEqual(
            stft.call_args.kwargs["hop_length"],
            round(10 * SAMPLE_RATE / 1000),
        )
        self.assertEqual(stft.call_args.kwargs["center"], True)

    def test_velocity_is_amplitude_scaled_and_low_cut_removes_quieter_bins(self) -> None:
        spectrum = _spectrum_with_amplitudes(
            {round(440 * N_FFT / SAMPLE_RATE): [0.5], 100: [0.1]}
        )
        a4_bin = round(440 * N_FFT / SAMPLE_RATE)
        with patch("audio_to_midi.librosa.stft", return_value=spectrum):
            notes = detect_notes(
                np.ones(1000),
                SAMPLE_RATE,
                velocity_low_cut=15,
                tilt_db_per_octave=0.0,
            )

        a4 = _midi_note_for_bin(a4_bin)
        self.assertEqual(set(notes), {a4})
        self.assertEqual(notes[a4][0][2], 64)

    def test_positive_tilt_boosts_high_bins_relative_to_low_bins(self) -> None:
        spectrum = _spectrum_with_amplitudes(
            {41: [0.2], 200: [0.2]}
        )
        with patch("audio_to_midi.librosa.stft", return_value=spectrum):
            notes = detect_notes(
                np.ones(1000),
                SAMPLE_RATE,
                velocity_low_cut=1,
                tilt_db_per_octave=12.0,
            )

        low_note = int(
            np.rint(
                librosa.hz_to_midi(
                    librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=N_FFT)[41]
                )
            )
        )
        high_note = int(
            np.rint(
                librosa.hz_to_midi(
                    librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=N_FFT)[200]
                )
            )
        )
        self.assertLess(notes[low_note][0][2], 25)
        self.assertGreater(notes[high_note][0][2], 25)

    def test_single_frame_transient_is_not_removed_by_duration_filter(self) -> None:
        hop_ms = HOP_LENGTH * 1000 / SAMPLE_RATE
        a4_bin = round(440 * N_FFT / SAMPLE_RATE)
        spectrum = _spectrum_with_amplitudes(
            {a4_bin: [0.0, 0.5, 0.0, 0.0]}
        )
        with patch("audio_to_midi.librosa.stft", return_value=spectrum):
            notes = detect_notes(
                np.ones(HOP_LENGTH * 4),
                SAMPLE_RATE,
                hop_length_ms=hop_ms,
                velocity_low_cut=1,
            )

        start, end, _ = notes[_midi_note_for_bin(a4_bin)][0]
        self.assertAlmostEqual(start, HOP_LENGTH / SAMPLE_RATE)
        self.assertAlmostEqual(end - start, HOP_LENGTH / SAMPLE_RATE)

    def test_contiguous_bins_merge_into_one_note_event(self) -> None:
        a4_bin = round(440 * N_FFT / SAMPLE_RATE)
        spectrum = _spectrum_with_amplitudes(
            {a4_bin: [0.5, 0.5, 0.0, 0.0]}
        )
        with patch("audio_to_midi.librosa.stft", return_value=spectrum):
            notes = detect_notes(
                np.ones(HOP_LENGTH * 4),
                SAMPLE_RATE,
                velocity_low_cut=1,
            )

        self.assertEqual(len(notes[_midi_note_for_bin(a4_bin)]), 1)

    def test_file_loading_uses_mono_audio_and_passes_options(self) -> None:
        with (
            patch(
                "audio_to_midi.librosa.load",
                return_value=(np.zeros(100, dtype=np.float32), SAMPLE_RATE),
            ) as load,
            patch(
                "audio_to_midi.detect_notes", return_value={}
            ) as detect,
        ):
            analyze_audio(
                Path("input.wav"),
                n_fft=1024,
                hop_length_ms=10,
                velocity_low_cut=23,
                tilt_db_per_octave=3.5,
            )

        self.assertEqual(load.call_args.kwargs["sr"], SAMPLE_RATE)
        self.assertTrue(load.call_args.kwargs["mono"])
        self.assertEqual(detect.call_args.kwargs["n_fft"], 1024)
        self.assertEqual(detect.call_args.kwargs["hop_length_ms"], 10)
        self.assertEqual(detect.call_args.kwargs["velocity_low_cut"], 23)
        self.assertEqual(detect.call_args.kwargs["tilt_db_per_octave"], 3.5)

    def test_rejects_invalid_settings(self) -> None:
        for kwargs in (
            {"n_fft": 256},
            {"hop_length_ms": 0},
            {"velocity_low_cut": 128},
            {"tilt_db_per_octave": 25},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                detect_notes(np.zeros(100), SAMPLE_RATE, **kwargs)

    def test_rejects_non_mono_audio(self) -> None:
        with self.assertRaisesRegex(ValueError, "mono"):
            detect_notes(np.zeros((100, 2)), SAMPLE_RATE)

    def test_progress_callback_reports_monotonic_completion(self) -> None:
        progress: list[float] = []
        samples = np.zeros(HOP_LENGTH * 3, dtype=np.float32)
        with patch(
            "audio_to_midi.librosa.stft",
            return_value=_spectrum_with_amplitudes({41: [0.0] * 4}),
        ):
            detect_notes(
                samples,
                SAMPLE_RATE,
                progress_callback=progress.append,
                hop_length_ms=DEFAULT_HOP_LENGTH_MS,
            )

        self.assertEqual(progress[0], 0.0)
        self.assertEqual(progress[-1], 1.0)
        self.assertEqual(progress, sorted(progress))

    def test_midi_export_preserves_detected_velocity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "output.mid"
            save_notes_as_midi({69: [(0.0, 0.1, 108)]}, output_path)
            midi_file = mido.MidiFile(output_path)

        note_on = next(
            message
            for message in midi_file.tracks[0]
            if message.type == "note_on" and message.velocity > 0
        )
        self.assertEqual(note_on.velocity, 108)

    def test_velocity_transform_shifts_and_expands_dynamics_without_mutation(self) -> None:
        original = {
            60: [(0.0, 0.5, 40)],
            64: [(0.5, 1.0, 80)],
        }

        transformed = transform_notes(
            original,
            velocity_shift=5,
            dynamics_percent=150,
        )

        self.assertEqual(
            [transformed[note][0][2] for note in (60, 64)],
            [35, 95],
        )
        self.assertEqual(transformed[60][0][:2], (0.0, 0.5))
        self.assertEqual(original[60][0][2], 40)

    def test_zero_dynamics_compresses_all_notes_to_the_mean(self) -> None:
        transformed = transform_notes(
            {60: [(0.0, 0.5, 30)], 64: [(0.5, 1.0, 90)]},
            dynamics_percent=0,
        )

        self.assertEqual(
            [transformed[note][0][2] for note in (60, 64)],
            [60, 60],
        )

    def test_midi_export_preserves_source_duration_after_last_note(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "output.mid"
            save_notes_as_midi(
                {69: [(0.0, 0.5, 90)]},
                output_path,
                duration_seconds=3.0,
            )
            midi_file = mido.MidiFile(output_path)

        self.assertAlmostEqual(midi_file.length, 3.0, delta=1 / 960)

    def test_conversion_keeps_trailing_audio_silence_in_midi_duration(self) -> None:
        duration_seconds = 1.0
        samples = np.zeros(int(SAMPLE_RATE * duration_seconds), dtype=np.float32)
        tone_samples = int(SAMPLE_RATE / 4)
        times = np.arange(tone_samples) / SAMPLE_RATE
        samples[:tone_samples] = 0.8 * np.sin(2 * np.pi * 440 * times)

        with tempfile.TemporaryDirectory() as directory:
            audio_path = Path(directory) / "input.wav"
            output_path = Path(directory) / "output.mid"
            sf.write(audio_path, samples, SAMPLE_RATE)
            convert_audio_to_midi(audio_path, output_path)
            midi_file = mido.MidiFile(output_path)

        self.assertAlmostEqual(
            midi_file.length, duration_seconds, delta=1 / 960
        )

    def test_preview_synth_generates_two_distinct_piano_presets(self) -> None:
        notes = {69: [(0.0, 0.2, 100)]}

        electric = synthesize_preview_audio(notes, 0.5, "Electric piano")
        basic = synthesize_preview_audio(notes, 0.5, "Basic piano")

        self.assertEqual(electric.shape, (round(0.5 * PLAYBACK_SAMPLE_RATE),))
        self.assertEqual(electric.dtype, np.float32)
        self.assertGreater(float(np.max(np.abs(electric))), 0.0)
        self.assertFalse(np.array_equal(electric, basic))
        self.assertTrue(np.all(electric[-100:] == 0))

    def test_preview_synth_none_preset_returns_silence(self) -> None:
        notes = {60: [(0.0, 0.25, 100)]}
        silent = synthesize_preview_audio(notes, 0.5, "None")

        self.assertEqual(silent.shape, (round(0.5 * PLAYBACK_SAMPLE_RATE),))
        self.assertEqual(silent.dtype, np.float32)
        self.assertTrue(np.all(silent == 0.0))

    def test_preview_synth_rejects_unknown_preset(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown sound preset"):
            synthesize_preview_audio({}, 1.0, "Unknown")

    def test_get_midi_output_names_returns_list(self) -> None:
        names = get_midi_output_names()
        self.assertIsInstance(names, list)
        self.assertTrue(all(isinstance(name, str) for name in names))

    def test_get_midi_output_names_includes_native_windows_ports(self) -> None:
        with (
            patch(
                "audio_to_midi_gui.mido.get_output_names",
                return_value=["Mido Port", "Shared Port"],
            ),
            patch(
                "audio_to_midi_gui._get_winmm_midi_output_names",
                return_value=["Windows Port", "Shared Port"],
            ),
        ):
            names = get_midi_output_names()

        self.assertEqual(
            names, ["Mido Port", "Shared Port", "Windows Port"]
        )

    def test_flush_midi_output_events_sends_up_to_current_time(self) -> None:
        app = AudioToMidiApp.__new__(AudioToMidiApp)
        fake_port = Mock()
        app._midi_output_port = fake_port
        app._midi_output_events = _build_timed_midi_events(
            {60: [(0.1, 0.3, 100), (0.5, 0.8, 90)]}
        )
        app._midi_event_index = 0

        app._flush_midi_output_events(0.35)

        self.assertEqual(app._midi_event_index, 2)
        self.assertEqual(
            [call.args[0].type for call in fake_port.send.call_args_list],
            ["note_on", "note_off"],
        )


class TransformControlTests(unittest.TestCase):
    def test_double_click_reset_restores_default_transform_values(self) -> None:
        app = AudioToMidiApp.__new__(AudioToMidiApp)
        app.velocity_shift = Mock()
        app.velocity_shift.get.return_value = 0.0
        app.dynamics_percent = Mock()
        app.dynamics_percent.get.return_value = 100.0
        app.velocity_shift_label = Mock()
        app.dynamics_label = Mock()
        app._raw_preview_notes = None

        app._reset_transform()

        app.velocity_shift.set.assert_called_once_with(0.0)
        app.dynamics_percent.set.assert_called_once_with(100.0)
        app.velocity_shift_label.set.assert_called_once_with("+0")
        app.dynamics_label.set.assert_called_once_with("100%")


class PlaybackControlTests(unittest.TestCase):
    def test_playback_finishes_when_cursor_reaches_end(self) -> None:
        app = AudioToMidiApp.__new__(AudioToMidiApp)
        app._playback_after_id = None
        app._is_playing = True
        app._playback_cursor = 4
        app._playback_samples = np.zeros(4, dtype=np.float32)
        app._playback_duration = 4 / PLAYBACK_SAMPLE_RATE
        app._playback_stream = Mock(active=True)
        app.playback_position = Mock()
        app.root = Mock()
        app._update_playback_time = Mock()
        app._set_playback_controls = Mock()

        app._update_playback_position()

        self.assertFalse(app._is_playing)
        self.assertEqual(app._playback_cursor, 4)
        app.playback_position.set.assert_called_with(app._playback_duration)
        app._set_playback_controls.assert_called_once_with()
        app.root.after.assert_not_called()

    def test_seek_release_uses_clicked_position(self) -> None:
        app = AudioToMidiApp.__new__(AudioToMidiApp)
        app._resume_after_seek = False
        app._playback_duration = 8.0
        app._playback_samples = np.zeros(
            round(8 * PLAYBACK_SAMPLE_RATE), dtype=np.float32
        )
        app._playback_cursor = 0
        app._is_playing = False
        app.seek_scale = Mock()
        app.seek_scale.winfo_width.return_value = 201
        app.playback_position = Mock()
        app._update_playback_time = Mock()

        app._on_seek_end(SimpleNamespace(x=150))

        app.seek_scale.set.assert_called_once_with(6.0)
        app.playback_position.set.assert_called_with(6.0)
        self.assertEqual(app._playback_cursor, round(6 * PLAYBACK_SAMPLE_RATE))


class PreviewLodTests(unittest.TestCase):
    def test_lod_threshold_can_be_tuned_separately_from_cluster_width(self) -> None:
        notes = {60: [(0.0, 0.4, 90)]}

        with patch(
            "audio_to_midi_gui.PREVIEW_LOD_NOTE_WIDTH_THRESHOLD_PX", 6.0
        ):
            _, spans = _preview_lod_spans(
                notes,
                duration=10.0,
                plot_width=100.0,
                row_height=10.0,
                pitch_max=60,
            )

        self.assertEqual(spans, [(0, 0, 1)])

    def test_preview_queues_note_raster_instead_of_canvas_rectangles(self) -> None:
        app = AudioToMidiApp.__new__(AudioToMidiApp)
        canvas = Mock()
        canvas.winfo_width.return_value = 500
        canvas.winfo_height.return_value = 200
        app.preview_canvas = canvas
        app._preview_render_request_id = 0
        app._preview_render_future = None
        app._preview_image_item = None
        app._preview_photo = None
        app._preview_timeline_duration = 0.0
        app._preview_zoom = 1.0
        app._playback_duration = 100.0
        app._playhead_item = None
        app._preview_notes = {
            60: [
                (1.0, 1.1, 90),
                (1.2, 1.3, 80),
                (4.0, 4.1, 70),
                (5.0, 6.0, 60),
            ]
        }
        app.preview_summary = Mock()
        app._queue_preview_raster = Mock()
        app._update_playhead_visual = Mock()

        app._render_preview(app._preview_notes)

        canvas.create_rectangle.assert_not_called()
        app._queue_preview_raster.assert_called_once()
        app.preview_summary.set.assert_called_once_with(
            "4 notes across 1 pitches  |  100.0 s"
        )

    def test_raster_renderer_draws_lod_clusters_and_full_notes(self) -> None:
        image = _render_preview_notes_image(
            {
                60: [
                    (1.0, 1.1, 90),
                    (1.2, 1.3, 80),
                    (4.0, 4.1, 70),
                ],
                61: [(5.0, 6.0, 60)],
            },
            duration=10.0,
            plot_width=100.0,
            plot_height=100.0,
            row_height=20.0,
            pitch_min=58,
            pitch_max=62,
        )

        self.assertEqual(image.size, (100, 100))
        self.assertEqual(image.getpixel((10, 44)), (76, 201, 240, 255))
        self.assertEqual(image.getpixel((55, 24)), (114, 239, 221, 255))

    def test_subpixel_notes_at_same_pitch_merge_into_visual_spans(self) -> None:
        notes = {
            60: [
                (1.0, 1.1, 90),
                (1.2, 1.3, 80),
                (4.0, 4.1, 70),
                (5.0, 6.0, 60),
            ]
        }
        original_notes = {
            pitch: intervals.copy() for pitch, intervals in notes.items()
        }

        pitch_group_size, spans = _preview_lod_spans(
            notes,
            duration=10.0,
            plot_width=100.0,
            row_height=10.0,
            pitch_max=60,
        )

        self.assertEqual(pitch_group_size, 1)
        self.assertEqual(spans, [(0, 3, 4), (0, 13, 13)])
        self.assertEqual(notes, original_notes)

    def test_short_notes_in_tiny_rows_share_a_pitch_group(self) -> None:
        notes = {
            64: [(1.0, 1.1, 90)],
            63: [(1.1, 1.2, 80)],
        }

        pitch_group_size, spans = _preview_lod_spans(
            notes,
            duration=10.0,
            plot_width=100.0,
            row_height=1.0,
            pitch_max=64,
        )

        self.assertEqual(pitch_group_size, 3)
        self.assertEqual(spans, [(0, 3, 4)])

    def test_velocity_raster_renderer_draws_stems_by_velocity(self) -> None:
        image = _render_velocity_preview_image(
            {
                60: [(1.0, 1.5, 127)],
                61: [(1.0, 1.5, 64), (5.0, 5.5, 32)],
            },
            duration=10.0,
            plot_width=100.0,
            plot_height=128.0,
        )

        self.assertEqual(image.size, (100, 128))
        # At x=10 (t=1.0s), pitch 60 (vel 127) reaches top y=0, while pitch 61 (vel 64)
        # is drawn on top in the lower half.
        top_pixel = image.getpixel((10, 0))
        mid_pixel = image.getpixel((10, 64))
        self.assertGreater(top_pixel[3], 0)
        self.assertGreater(mid_pixel[3], 0)
        self.assertNotEqual(top_pixel[:3], mid_pixel[:3])
        # At x=50 (t=5.0s), vel 32 should be empty near top and painted near bottom.
        self.assertEqual(image.getpixel((50, 10))[3], 0)
        self.assertGreater(image.getpixel((50, 120))[3], 0)

    def test_velocity_preview_queues_raster_and_draws_velocity_axis(self) -> None:
        app = AudioToMidiApp.__new__(AudioToMidiApp)
        preview_canvas = Mock()
        preview_canvas.winfo_width.return_value = 500
        preview_canvas.winfo_height.return_value = 200
        velocity_canvas = Mock()
        velocity_canvas.winfo_width.return_value = 500
        velocity_canvas.winfo_height.return_value = 200
        app.preview_canvas = preview_canvas
        app.velocity_canvas = velocity_canvas
        app._preview_render_request_id = 0
        app._preview_render_future = None
        app._preview_image_item = None
        app._preview_photo = None
        app._velocity_render_request_id = 0
        app._velocity_render_future = None
        app._velocity_image_item = None
        app._velocity_photo = None
        app._preview_timeline_duration = 0.0
        app._preview_zoom = 1.0
        app._playback_duration = 10.0
        app._playhead_item = None
        app._velocity_playhead_item = None
        app._preview_notes = {60: [(1.0, 2.0, 90)]}
        app.preview_summary = Mock()
        app._queue_preview_raster = Mock()
        app._queue_velocity_raster = Mock()
        app._update_playhead_visual = Mock()

        app._render_preview(app._preview_notes)

        app._queue_preview_raster.assert_called_once()
        app._queue_velocity_raster.assert_called_once()
        axis_labels = [
            call.kwargs["text"]
            for call in velocity_canvas.create_text.call_args_list
            if "text" in call.kwargs and not str(call.kwargs["text"]).endswith("s")
        ]
        self.assertEqual(axis_labels, ["127", "96", "64", "32", "0"])


if __name__ == "__main__":
    unittest.main()
