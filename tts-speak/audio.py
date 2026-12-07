"""소리 재생·저장 공통 코드 (터미널 앱 speak.py, 화면 앱 gui.py가 같이 씀)."""

from __future__ import annotations

import time
import wave
from pathlib import Path

from engines import Audio


def to_int16(samples):
    import numpy as np

    a = np.asarray(samples)
    if a.dtype == np.int16:
        return a
    return (np.clip(a.astype(np.float32), -1.0, 1.0) * 32767).astype(np.int16)


def save_wav(audio: Audio, out_dir: Path, index: int) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{index:03d}.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(audio.sample_rate)
        w.writeframes(to_int16(audio.samples).tobytes())
    return path


def _sd():
    try:
        import sounddevice as sd
    except ImportError as e:
        raise RuntimeError("sounddevice가 없습니다: pip install -r requirements.txt") from e
    return sd


def play(audio: Audio) -> None:
    """끝까지 재생한다 (stop()을 부르면 중간에 끝남)."""
    sd = _sd()
    sd.play(to_int16(audio.samples), audio.sample_rate)
    sd.wait()


def stop() -> None:
    try:
        _sd().stop()
    except RuntimeError:
        pass
