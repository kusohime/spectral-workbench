# User guide

## The evidence colours

- **Cyan — measured peak:** a local maximum in an analyzed spectrum. Frequency,
  time, and dBFS are measurements from the current analysis parameters.
- **Amber — tracked partial:** a trajectory inferred by linking compatible
  measured peaks through adjacent frames.
- **Violet — inferred F0 or note:** a harmonic interpretation. It can be useful,
  but it is not the same thing as energy measured at that frequency.

The table always retains measured Hz alongside the pitch approximation.

## Import, select, and inspect

Choose **Import audio** for WAV, AIFF, FLAC, MP3, M4A, or OGG. The waveform appears
immediately. Drag either translucent selection in the waveform or spectrogram;
they stay aligned. Scroll to zoom and drag to pan in the plots.

After analysis, hovering over the spectrogram reports time, the nearest
frequency bin, pitch label, and dBFS in the status bar. The right panel switches
between logarithmic and linear frequency display without changing measured
data. The **Spectrum slice** tab can power-average the selected range or freeze
one STFT frame. That choice also drives the table: frozen mode shows the
measured peaks at that instant, while averaged mode shows overlapping tracks
and the strongest measured peaks in the selected range.

## Record a sound

1. Choose an input from the microphone menu. Use the refresh button if a device
   was attached after launch.
2. Watch the input meter and avoid the red **CLIP** indication.
3. Choose **Record**, then pause/resume as needed, and **Stop**.
4. Leave **Analyze after stop** enabled for immediate offline analysis.
5. Choose **Save original…** for a standalone float WAV, or save a project; a
   project embeds recorded audio automatically.

The recorder uses the selected device's advertised default sample rate. It
never analyzes or writes files in the real-time audio callback.

## Choose the right mode

### Spectral-partial analysis

Use this for timbre, bells, percussion, multiphonics, prepared instruments,
electronics, and harmonic or inharmonic sustained sounds. A long range produces
trajectories; the spectrum tab supplies a static averaged view. The table shows
average frequency/amplitude, duration, stability, confidence, and optional
harmonic interpretation.

The F0 menu contains several candidates. Enter a manual value if musical or
acoustic knowledge is better than the estimate. Applying an F0 compares every
component with its nearest harmonic and reports both deviations; only close
components receive a harmonic number. It does not remove unassigned ones.

### Monophonic pitch tracking

Use this for one voice or melodic instrument. The violet line is a continuous
YIN contour. Derived note events are separate table rows. Vibrato and glissando
remain continuous even when note boundaries are shown.

### Experimental polyphonic notes

Use this only when conventional chord hypotheses are helpful. The measured
averaged peaks remain in the table; inferred notes are violet and include
confidence/support. Select an inferred row and use **Correct Hz**, **Relabel**,
or **Delete false detection**. Do not interpret a low-confidence result as an
objective chord transcription.

## Advanced analysis controls

- A larger window separates closer low frequencies but smears attacks.
- A smaller hop gives denser time tracking at greater computation/memory cost.
- The absolute threshold and margin above the adaptive local noise floor both
  have to be satisfied.
- Prominence rejects shallow shoulders around stronger components.
- Tracking tolerance and allowed gaps determine whether trajectories continue.
- **Retain transient peaks** keeps short attack information. Disabling it or
  enabling unstable suppression affects track filtering, not the source audio.

When in doubt, start with the defaults and change window size first.

## Correct tracks and audition

Select rows in the sortable table. Available operations include:

- hide/show and mute/unmute;
- mark/unmark for pitch-oriented and resynthesized-WAV export;
- merge mistakenly separated tracks;
- split at a chosen time;
- relabel or correct a frequency;
- delete a false detection;
- hear the relevant source region.

**Selected partials**, **All detected partials**, and **Reduced collection** use
additive sine resynthesis. This is a diagnostic audition; it does not include
the source's noise/transient residual or original phases.

## Reduce a dense spectrum

Choose strongest, most stable, or register order; set a count, stability and
amplitude floor, and near-duplicate tolerance. Optional operations are
transposition, octave folding into a target range, and 12/24/48/custom EDO
quantization. The pitch-stack tab shows the comparison. Every reduced row keeps
its original frequency, source IDs, and operation history.

## Export

- **CSV:** a metadata row plus numeric rows for peaks, tracks, track points,
  pitch contours, inferred notes, and reductions, with settings/provenance
  repeated for portability.
- **JSON:** complete analysis, settings, spectrogram arrays, edits, reduction,
  and provenance.
- **Text:** exact Hz, display pitch, cent deviation, and reduction history.
- **PNG:** the visible spectrogram with selection and partial annotations.
- **MIDI:** channel-per-note pitch bend with RPN bend-range setup. Read the
  warning; ordinary MIDI cannot preserve arbitrary frequencies exactly.
- **MusicXML:** a practical vertical pitch stack with exact-Hz annotations, not
  rhythmic transcription.
- **WAV:** additive resynthesis of selected tracks, a reduction, or the detected
  spectrum.

## Projects

`.swork` projects are ZIP containers with readable `project.json`, compressed
numeric arrays, and embedded audio for recordings. Imported audio normally
stays external and is referenced by relative and original absolute paths. If it
has moved, reopening presents a relink warning instead of silently dropping the
source. Manual edits, selections, tuning, analysis/reduction/export settings,
and results are preserved.
