# Audio to MIDI

<img width="936" height="1079" alt="Screenshot 2026-12-13 112857" src="https://github.com/user-attachments/assets/d53b72d4-6e46-4925-a17d-5fb3ba2f6630" />

An amplitude-based audio-to-MIDI converter. It analyzes each FFT frame
independently and maps every frequency bin above the velocity cutoff to its
nearest MIDI key. It does not track pitch, suppress harmonics, or separate
sources, so vocal formants, overtones, noise, and percussion transients can all
create notes. Dense, overlapping MIDI output is expected.

## Setup

Use Python 3.15 or newer:

```powershell
python -m pip install -r requirements.txt
```

## Convert a file

```powershell
python audio_to_midi.py "input.wav" "output.mid"
```

Audio files supported by the installed decoder can be used as input, including
MP3 when MP3 decoding is available in the librosa audio backend.

The desktop app and CLI support the same analysis controls:

* **FFT resolution**: 512, 1024, 2048, 4096, or 8192 points (default: 4096).
  Larger values separate nearby frequencies more clearly but smear short
  transients over more time.
* **Hop length**: milliseconds between FFT frames (default: 20 ms). Smaller
  values give more precise note timing at the cost of more processing.
* **MIDI velocity low cut**: discard bins whose amplitude-derived MIDI velocity
  is below this value.
* **Audio low/high cut (Hz)**: remove frequencies below the low-cut setting or
  above the high-cut setting before note detection. Set either value to `0` to
  disable that filter; the default is unfiltered audio.
* **Tilt**: adjust the spectral amplitude by dB per octave before velocity
  mapping (default: +4.5 dB/octave). Positive values boost frequencies above
  the 1 kHz pivot; negative values boost frequencies below it. The allowed
  range is -24 to +24 dB/octave.

FFT-bin magnitudes are normalized for the Hann window and mapped linearly to
MIDI velocity 1–127. Each detected key stays on while any bin mapped to that key
remains above the velocity cutoff. No pitch tracking or maximum-bin limit is
applied. The exported MIDI end-of-track time preserves the source audio
duration, including leading or trailing silence.

Optional CLI settings:

```powershell
python audio_to_midi.py "input.wav" "output.mid" `
  --fft-resolution 4096 --hop-length-ms 20 --velocity-low-cut 15 `
  --tilt-db-per-octave 4.5 --audio-low-cut-hz 80 `
  --audio-high-cut-hz 12000 --velocity-shift 0 --dynamics-percent 100
```

## Desktop app

Install the requirements above, then launch the drag-and-drop GUI:

```powershell
python audio_to_midi_gui.py
```

Drop one audio file into the window or choose it with **Browse...**. The piano
roll preview updates automatically when the file or analysis settings change.
Use the **Pre-Analysis**, **Analysis**, **Post-Analysis**, and **Progress Log**
tabs above the preview to switch between their controls and progress output.
The Pre-Analysis tab's low and high cut controls filter frequencies below or
above the specified Hz values before note detection; `0` disables either cut.
Click **Convert to MIDI** to save its result. When analysis finishes, the app asks
where to save the MIDI file. The tab area adjusts to the selected tab's content
to preserve preview space. The preview fits all
detected notes initially; use the mouse wheel to zoom and middle-button drag to
pan. At zoom levels where notes occupy only a few screen pixels, the preview
combines them into visual clusters; the MIDI used for playback and export is
unchanged. Use the controls below the preview to play or pause the synthesized
MIDI with one toggle button, seek through it, and switch between electric-piano
and basic-piano sounds. A white playhead marks the current position in the piano
roll. The post-analysis MIDI velocity controls add a global velocity shift and
compress or expand dynamics around the mean velocity.
These are lightweight synthesized timbres rather than sampled soundfonts.
To send the preview's MIDI note events to a system MIDI device, open the
**Sound Preview** tab, choose a device in **MIDI output** (use **Refresh** to
rescan), then press **Play**. Choosing **None** disables external MIDI output.
To tune the preview LOD in code, adjust `PREVIEW_LOD_NOTE_WIDTH_THRESHOLD_PX`,
`PREVIEW_LOD_TIME_BIN_WIDTH_PX`, and `PREVIEW_LOD_PITCH_GROUP_HEIGHT_PX` in
`audio_to_midi_gui.py`. Raising the note-width threshold merges more notes;
raising the time-bin or pitch-group dimensions makes clusters broader or taller.
The note raster is prepared on a background worker and displayed as a single
image; Tk canvas updates remain on the UI thread.

The GUI file picker accepts MP3, WAV, FLAC, OGG, AIFF, and AU files. Audio
decoding depends on the formats supported by librosa and its installed backend.
