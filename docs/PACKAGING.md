# Packaging and distribution

## Reproducible environment

`uv.lock` pins the tested dependency graph. From the project root:

```powershell
uv sync --frozen --extra dev --extra build
uv run pytest
```

Build installers on the target operating system; PyInstaller is not a
cross-compiler. The initial supported binary target is Windows x64.

## Windows one-folder build

The recommended first distribution is one-folder, which is easier to inspect,
start, and diagnose than a self-extracting one-file executable:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_windows.ps1
```

The result is `dist/SpectralWorkbench/`. Test that folder on a clean Windows VM
with no Python, FFmpeg, or developer tools installed. Check import of WAV, FLAC,
MP3, and M4A; microphone selection/recording; playback; all exports; project
reopen; and an analysis long enough to load SciPy native libraries.

After clean-machine verification, wrap the folder with Inno Setup or WiX. Keep
the application folder layout intact, include `LICENSE` and
`THIRD_PARTY_NOTICES.md`, and eventually sign the executable and installer.

## Why not one-file yet

One-file PyInstaller extracts native Qt, SciPy, PortAudio, libsndfile, and codec
libraries on every launch. That increases startup time, antivirus false
positives, and debugging difficulty. Evaluate it only after the one-folder
build is stable.

## Codec and license audit

PyAV wheels contain/link FFmpeg components whose enabled codecs determine the
license obligations. Before public distribution:

1. inventory the exact wheel and FFmpeg configuration;
2. prefer an LGPL-compatible build unless the application will be distributed
   under GPL-compatible terms;
3. include Qt/libsndfile/FFmpeg notices and source offers as required;
4. test patent-sensitive formats in each intended jurisdiction;
5. preserve the third-party license files collected by the build recipe.

See [third-party notices](../THIRD_PARTY_NOTICES.md) and
[FFmpeg's legal checklist](https://ffmpeg.org/legal.html).

## Release checklist

- Run fixture generation, examples, accuracy benchmark, and the full tests.
- Build with the frozen lock.
- Launch the packaged executable and analyze the included bell fixture.
- Verify no network access is required and audio remains local.
- Inspect the final folder for Qt platform/audio plugins and native DLLs.
- Test at 100%, 150%, and 200% display scaling.
- Verify projects saved by the previous release and a missing-source relink.
- Record app version, lock hash, target OS, and binary checksums.
