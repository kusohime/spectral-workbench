# Known limitations

This release is a useful offline workbench, not a claim of perfect acoustic
transcription.

- **Time/frequency resolution is finite.** Components closer than roughly a few
  main-lobe widths can merge. Large windows smear attacks; small windows merge
  low modes. Zero padding only improves interpolation sampling.
- **Hann sidelobes can expose weak shoulders** near very loud components at
  extreme dynamic ranges. Local-floor/prominence filtering reduces them, but a
  future selectable Blackman–Harris window would improve high-dynamic-range
  modal work at the cost of a wider main lobe.
- **Tracking uses framewise predictive assignment.** Crossing or nearly
  coincident trajectories may still exchange identity; manual merge/split is
  provided.
- **Stability is not a noise classifier.** Short components can be attacks;
  noise-like residual/band modelling is not implemented. The app keeps
  transient peaks when requested instead of silently calling them noise.
- **Mono downmix can cancel antiphase stereo.** Per-channel analysis and a
  channel chooser are future work.
- **Monophonic YIN can make octave errors** on missing fundamentals, strong
  overtones, noise, or more than one source. Note segmentation is deliberately
  simple and not rhythmic transcription.
- **Polyphonic notes are experimental.** Missing fundamentals, shared harmonics,
  close notes, inharmonic spectra, and unknown timbres are ambiguous. There is
  no ML model or source separation, by design.
- **Recording is analyzed after stop.** The input meter is live, but accurate
  real-time partial trajectories are not attempted in version 1.
- **Resynthesis is approximate.** It uses sine partials, interpolated envelopes,
  deterministic phase, fades, and global normalization. It omits residual noise,
  transients, and original phase.
- **MIDI is bounded by the format.** Independent bends use at most 15
  non-percussion channels and assume the receiver honors the emitted RPN bend
  range. Fourteen-bit bends and note-range limits introduce small errors. CSV
  and JSON are authoritative for exact values; MPE profiles are not yet emitted.
- **MusicXML is a pitch stack.** It uses fractional `<alter>` values and lyrics
  for exact Hz/cents. Engravers differ in microtonal support, and rhythmic score
  transcription is outside scope.
- **Codec support depends on the packaged FFmpeg build.** WAV/AIFF/FLAC are the
  most predictable. Some AAC/M4A variants, DRM, or malformed files may fail.
- **Long selections are memory intensive.** Display data is decimated, but the
  current analysis keeps the selected full-resolution STFT and peak data in
  memory. Tiled out-of-core spectrograms are future work.
- **Undo/redo is not implemented.** Projects preserve the current corrected
  state, but destructive detection edits should be preceded by saving a project.
- **No plugin host, SDIF, spectral painting, morphing, residual separation,
  orchestration database, multitrack DAW, or cloud processing** is included.
