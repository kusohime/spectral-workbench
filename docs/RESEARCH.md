# Research: composer-facing spectral analysis tools

Research checked 17 July 2026. The comparison is intentionally about workflow,
not feature-count parity.

Current-status caveat: SPEAR remains conceptually important but its official
page lists macOS 0.8.2 from 2021 and an older Windows build. IRCAM's 2025 DAFx
paper describes AudioSculpt as deprecated after its Carbon-based monolithic
architecture became obsolete and presents actively maintained, open-source
[Partiels](https://github.com/Ircam-Partiels/Partiels) as its successor. At the
research cutoff, Partiels 2.5.0 had been released on 2 July 2026. Sonic
Visualiser's current official release notes list 5.2.1 (March 2025). These dates
matter: the older tools are workflow references, not dependencies selected for
this implementation.

## What the established tools teach us

### SPEAR

SPEAR (Sinusoidal Partial Editing Analysis and Resynthesis) treats a sound as
editable sinusoidal trajectories. Its core value for a composer is direct: see
frequency/amplitude tracks, select or reshape them, and hear additive
resynthesis. Its track view makes continuity visible instead of reducing a
sound to one chord-shaped snapshot.

Useful lesson for this project: partial tracks must be first-class objects that
can be selected, hidden, corrected, reduced, and auditioned. Full freehand
spectral painting and arbitrary time-warp editing are valuable but are not
needed for a first release.

Source: [SPEAR home page](https://www.klingbeil.com/spear/).

### AudioSculpt and Partiels

AudioSculpt combined sonograms, partial tracking, F0 analysis, markers,
selection-based processing, filtering, and SDIF-oriented interchange. Its
partial tracker explicitly supports harmonic and inharmonic sounds and displays
the result as time-varying break-point functions. AudioSculpt is now a legacy
reference; IRCAM's current Partiels project is the more relevant comparison.

Partiels organizes waveform/analysis tracks, lets analyses depend on corrected
upstream analyses, and can visualize, edit, organize, and export analysis data.
IRCAM's current plugin set covers FFT, F0, transient, formant, and partial
tracking. This argues for transparent analysis parameters and editable results,
but not for recreating a general plugin host.

Useful lesson for this project: keep inferred F0 separate from measured peaks,
allow manual F0 override, and rerun harmonic labelling without discarding
inharmonic peaks. Track editing and data/image export belong in version 1;
plugin hosting, SDIF, cross-synthesis, and a graph of interdependent analysis
plugins do not.

Sources:

- [AudioSculpt partial tracking manual](https://support.ircam.fr/docs/AudioSculpt/3.0/co/Partial%20Tracking%20Analysis_1.html)
- [IRCAM Partiels course and feature summary](https://www.ircam.fr/en/events/softwares-training/partiels-oct2026)
- [Partiels analysis chaining](https://discussion.forum.ircam.fr/t/partiels-v1-1-0-new-release/50996)
- [Partiels 2025 paper](https://dafx.de/paper-archive/2025/DAFx25_paper_66.pdf)
- [Partiels repository and releases](https://github.com/Ircam-Partiels/Partiels)

### Sonic Visualiser

Sonic Visualiser's strength is a responsive, layered inspection model:
waveform, spectrogram, annotations, notes, and plugin-generated measurements can
share an aligned time axis. It supports region selection and looping, multiple
resolutions, editable annotations, synchronized sonification, and export. Its
spectrogram exposes window/scale/display parameters while keeping normal
navigation approachable.

Useful lesson for this project: waveform and spectrogram should stay aligned;
selection, cursor readout, zoom, looping, and overlays are core functions.
General-purpose layer stacks, arbitrary third-party Vamp plugins, and multiple
independent panes would add more interface machinery than this focused tool
needs.

Sources:

- [Sonic Visualiser features](https://sonicvisualiser.org/features.html)
- [Sonic Visualiser 5 reference](https://www.sonicvisualiser.org/doc/reference/5.0.0/en/)

### Loris and Praat

Loris links reassigned spectral peaks across frames and models each component
with frequency, amplitude, and bandwidth/noisiness. It demonstrates that a
component need not be forced into a harmonic series and that a noisiness measure
can be musically useful. Its bandwidth-enhanced model, SDIF workflow, morphing,
and advanced resynthesis are beyond the first release.

Praat demonstrates a productive separation between a configurable spectrogram,
a spectral slice, and monophonic pitch contours. It is a useful reference for
continuous pitch inspection, but its speech/formant/statistics breadth is not
part of this application's purpose.

Sources:

- [Loris overview](https://www.cerlsoundgroup.org/Loris/)
- [Praat introduction](https://praat.org/manual/Intro.html)

### Tony and SpectraLayers

[Tony](https://www.sonicvisualiser.org/tony/) is a useful focused reference for
monophonic work: it shows waveform/spectrogram, continuous pYIN pitch, and
discrete notes together; source, pitch, and note sonification expose mistakes;
and note split/merge/delete remains manual. This supports the decision to keep
the continuous contour primary and segmentation derived. Tony's last official
release is older (2.1.1 in 2019), so its workflow is more relevant than its
release stack.

[SpectraLayers](https://www.steinberg.net/spectralayers/) demonstrates excellent
selected-region audition, harmonic selection, non-destructive layers, and
tonal/transient/noise component separation. Its spectral painting, AI unmixing,
restoration modules, ARA/DAW integration, and layer mixer define exactly the
complexity this analytical composer tool avoids. “Tonal / transient /
noise-like” is useful vocabulary, but a short transient peak must not be
silently renamed noise.

## Stable partials versus noise

The reviewed systems expose different versions of the same distinction:

1. energy must rise above a local or global floor;
2. a partial must remain linkable across adjacent time frames;
3. frequency and amplitude continuity raise confidence;
4. minimum duration suppresses isolated peaks;
5. transients and bandwidth/noisiness should remain available as a separate
   class, not silently deleted.

This project therefore reports confidence and stability instead of declaring a
binary truth. A peak can be measured but excluded from the default stable-track
view; users can reveal transient and short-lived components.

## Version-1 boundary

Include now:

- aligned waveform, spectrogram, selection, cursor, zoom, and loop playback;
- frame and averaged spectra;
- interpolated peaks with adaptive noise-floor and confidence values;
- editable sinusoidal tracks with harmonic or inharmonic interpretation;
- a separate continuous monophonic tracker;
- explicitly experimental polyphonic note hypotheses;
- tunings, pitch spelling, reduction, additive audition, data/image/MIDI/
  MusicXML/WAV export, and project persistence.

Defer or simplify:

- real-time high-accuracy partial tracking (record first, analyze offline);
- a plugin SDK/host, SDIF ecosystem, spectral painting, morphing, and
  phase-coherent reconstruction;
- DAW editing, multitrack mixing, source separation, and score-quality rhythmic
  transcription;
- automatic orchestration and instrument-range databases;
- machine-learned transcription that would require model downloads or remote
  services.
