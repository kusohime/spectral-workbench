# Third-party notices

Spectral Workbench's own source is MIT licensed. A packaged application also
contains or links to third-party components. This summary is not a substitute
for the license text shipped by each dependency.

| Component | Role | Upstream license family |
|---|---|---|
| Python | Runtime | PSF |
| NumPy | arrays and FFT preparation | BSD-3-Clause |
| SciPy | windows, filtering, peak finding, assignment, resampling | BSD-3-Clause |
| PySide6 / Qt | desktop interface | LGPLv3 / GPL / commercial options |
| pyqtgraph | plots and image export | MIT |
| SoundFile | audio adapter | BSD; wheels use libsndfile |
| libsndfile | lossless audio codecs | LGPL-2.1-or-later |
| SoundDevice | PortAudio adapter | MIT |
| PortAudio | microphone and playback backend | MIT-style |
| PyAV | Python FFmpeg bindings | BSD-3-Clause |
| FFmpeg libraries | compressed audio codecs | LGPL or GPL depending build/options |
| Mido | MIDI file writing | MIT |
| PyInstaller | application bundling | GPL with bootloader exception |

The test corpus includes `tests/fixtures/recorded_piano_c_d_e.ogg`, a real piano
recording published under the CC0 1.0 public-domain dedication by LuisCG11 /
Busca tu equilibrio… (Namaste). Source and license record:
https://commons.wikimedia.org/wiki/File:C-D-E.ogg

Before distributing binaries:

- retain Qt, libsndfile, FFmpeg, and other required notices and license texts;
- use a compatible LGPL-only FFmpeg build unless GPL distribution is intended;
- publish or offer corresponding sources where an included license requires it;
- permit replacement/relinking of LGPL components as required by the chosen
  distribution model;
- review patents and local law for codecs such as AAC/M4A and MP3;
- create the final notices from the exact lock file and binary build, not only
  this development summary.

Useful upstream references include [Qt licensing](https://www.qt.io/licensing/),
[FFmpeg legal information](https://ffmpeg.org/legal.html), and the package
metadata recorded in `uv.lock`.
