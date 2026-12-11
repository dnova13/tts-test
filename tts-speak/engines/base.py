"""엔진 공통 모양.

엔진은 글을 받아 소리를 만든다. 두 가지 중 하나로 돌려준다:
- Audio: 소리 데이터 (실행 앱이 재생)
- None: 엔진이 직접 소리를 냈음 (컴퓨터 내장 목소리)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class Audio:
    sample_rate: int
    samples: Any  # numpy 배열 (모노, float32 또는 int16)

    @property
    def seconds(self) -> float:
        return len(self.samples) / self.sample_rate


class Engine:
    """모든 엔진의 부모. model_dir은 모델 폴더, spec은 model.json 내용."""

    def __init__(self, model_dir: Path, spec: dict) -> None:
        self.model_dir = model_dir
        self.spec = spec

    def file(self, key: str, required: bool = True) -> Path | None:
        """model.json에 적힌 파일 이름을 모델 폴더 기준 경로로 바꾼다."""
        name = self.spec.get(key)
        if not name:
            if required:
                raise ValueError(f"model.json에 '{key}'가 없습니다")
            return None
        path = (self.model_dir / name).resolve()
        if not path.exists():
            raise FileNotFoundError(f"모델 파일이 없습니다: {path}")
        return path

    def speak(self, text: str, lang: str | None = None) -> Audio | None:
        """lang: 읽을 글의 언어 (ko, ja ...). 없으면 모델 언어. 지원하지 않는 엔진은 무시한다."""
        raise NotImplementedError

    def stop(self) -> None:
        """읽는 중이면 멈춘다 (필요한 엔진만)."""
