"""MeloTTS 엔진 (PyTorch, CPU).

필요한 것: MeloTTS 설치 (pip install -e <MeloTTS 폴더>, python -m unidic download)

model.json 예 (내가 학습한 모델):
{
  "engine": "melo",
  "language": "KR",
  "config": "config.json",
  "ckpt": "G_10000.pth",
  "speaker": "myvoice",
  "device": "cpu"
}
config·ckpt를 빼면 MeloTTS의 한국어 사전 학습 모델을 받아서 쓴다 (2단계 "말하기 먼저").
아직 실제로 시험하지 않았다.
"""

from __future__ import annotations

import sys
import types

from .base import Audio, Engine


def _stub_japanese_mecab() -> None:
    """일본어용 MeCab(mecab-python3) 대신 빈 모듈을 넣는다.

    MeloTTS는 쓰지 않는 언어 모듈까지 전부 불러오는데, 일본어 모듈이 MeCab을 요구한다.
    그런데 맥·윈도우는 파일 이름의 대소문자를 구분하지 않아서 일본어용 `MeCab`과
    한국어용 `mecab`(python-mecab-ko, g2pkk가 씀) 폴더가 겹쳐 둘 중 하나가 깨진다.
    한국어만 쓰므로 한국어용만 설치하고, 일본어용은 이 빈 모듈로 대신한다.
    """
    try:
        import MeCab  # noqa: F401 - 진짜가 있으면 그대로 쓴다
        return
    except ImportError:
        pass

    class Tagger:  # japanese.py가 불러올 때 Tagger()를 만들기만 한다
        def __init__(self, *args, **kwargs) -> None:
            pass

        def parse(self, *args, **kwargs):
            raise RuntimeError("이 환경은 일본어를 지원하지 않습니다 (한국어 전용)")

    stub = types.ModuleType("MeCab")
    stub.Tagger = Tagger
    sys.modules["MeCab"] = stub


class MeloEngine(Engine):
    def __init__(self, model_dir, spec) -> None:
        super().__init__(model_dir, spec)
        _stub_japanese_mecab()
        try:
            from melo.api import TTS  # type: ignore[import-not-found]
        except ImportError as e:
            raise RuntimeError(f"MeloTTS를 불러올 수 없습니다: {e} (tts-speak/README.md 참고)") from e

        config = self.file("config", required=False)
        ckpt = self.file("ckpt", required=False)
        self.tts = TTS(
            language=spec.get("language", "KR"),
            device=spec.get("device", "cpu"),
            config_path=str(config) if config else None,
            ckpt_path=str(ckpt) if ckpt else None,
        )
        # spk2id는 MeloTTS의 HParams 객체라서 일반 dict로 바꿔 쓴다
        speakers = dict(self.tts.hps.data.spk2id.items())
        name = spec.get("speaker") or next(iter(speakers))
        if name not in speakers:
            raise ValueError(f"화자 '{name}'이 없습니다. 있는 것: {list(speakers)}")
        self.speaker_id = speakers[name]

    def speak(self, text: str, lang: str | None = None) -> Audio | None:
        # output_path가 없으면 소리 데이터를 돌려준다
        samples = self.tts.tts_to_file(text, self.speaker_id, None,
                                       speed=float(self.spec.get("speed", 1.0)), quiet=True)
        return Audio(self.tts.hps.data.sampling_rate, samples)
