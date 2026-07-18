from __future__ import annotations

import numpy as np
import soundfile as sf

from spectral_workbench.cli import main


def test_monophonic_cli_wav_export_is_not_silent(tmp_path) -> None:
    sample_rate = 44_100
    time = np.arange(sample_rate, dtype=float) / sample_rate
    samples = 0.45 * np.sin(2.0 * np.pi * 445.0 * time)
    source = tmp_path / "mono.wav"
    output = tmp_path / "mono_resynthesis.wav"
    sf.write(source, samples.astype(np.float32), sample_rate)

    assert main([str(source), "--mode", "monophonic", "--wav", str(output)]) == 0
    rendered, rendered_rate = sf.read(output, dtype="float32")
    assert rendered_rate == sample_rate
    assert float(np.max(np.abs(rendered))) > 0.1
