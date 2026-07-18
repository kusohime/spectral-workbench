# Staged implementation plan

The stages form usable vertical slices. Each stage is run and tested before the
next is accepted.

1. **Foundation and audio:** package structure, source/analysis data separation,
   WAV/AIFF/FLAC/MP3/M4A import, microphone state machine, waveform, playback,
   selection, and lossless recording save.
2. **Spectrogram inspection:** offline STFT, linear/log frequency display,
   frequency limits, cursor readout, zoom/scroll, frozen frame, and range
   average.
3. **Measured spectral peaks:** adaptive floor, interpolated peaks, amplitude,
   confidence, advanced controls, overlay, and sortable table.
4. **Pitch and harmonic interpretation:** configurable reference/EDO/spelling,
   exact and approximated values, F0 candidates/manual override, harmonic
   number, and deviation reports.
5. **Compositional reduction:** register/strength/stability/deduplication/limit,
   transpose, range compression, quantization, provenance, comparison, and
   pitch-stack view.
6. **Partial tracking:** link peaks through time, show trajectories, compute
   duration/stability, hide/mute/select, merge/split/delete/relabel, mark for
   export, and track resynthesis.
7. **Separate analysis modes:** continuous monophonic YIN contour and note
   boundaries; experimental polyphonic note hypotheses with confidence and
   manual correction.
8. **Audition and export:** source/selection/individual/selected/reduced playback,
   loop, sine resynthesis, CSV/JSON/text/PNG/MIDI/MusicXML/WAV.
9. **Projects and packaging:** `.swork` persistence, recorded-audio assets,
   moved-file warning/relinking, PyInstaller recipe, user and method guides.
10. **Final verification:** generated fixtures (sine, scale, harmonic,
    inharmonic, dyad, chord, noise-rich, bell, glissando, vibrato, transient,
    silence/noise), multi-rate/window accuracy report, export round trips, and
    offscreen GUI launch test.

The acceptance rule is compositional usefulness rather than unsupported claims:
measured peaks, inferred fundamentals, and inferred notes remain visibly
distinct; exact frequency is never overwritten by a notation approximation.

