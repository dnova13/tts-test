"""GPT-SoVITS 엔진 (PyTorch, CPU).

필요한 것:
- GPT-SoVITS 코드 폴더 (model.json의 engine_repo, 보통 tts-train/engines/GPT-SoVITS)
- 그 폴더의 설치(requirements)와 사전 학습 모델(pretrained_models)
- 모델 폴더: GPT 가중치(.ckpt), SoVITS 가중치(.pth), 참고 음성(.wav)과 그 문장

model.json 예:
{
  "engine": "gptsovits",
  "engine_repo": "../../../tts-train/engines/GPT-SoVITS",
  "language": "ko",
  "gpt": "myvoice-e15.ckpt",
  "sovits": "myvoice_e8.pth",
  "ref_audio": "ref.wav",
  "ref_text": "참고 음성에서 말한 문장",
  "device": "cpu"
}
gpt·sovits를 빼면 GPT-SoVITS 기본 사전 학습 모델(v2)로 참고 음성을 흉내 낸다.

GPT-SoVITS의 TTS_infer_pack(공식 api_v2.py가 쓰는 것)을 같은 프로세스에서 부른다.
아직 실제 모델로 시험하지 않았다. 버전에 따라 함수 이름이 다를 수 있다.
"""

from __future__ import annotations

import os
import sys

from .base import Audio, Engine


class GptSovitsEngine(Engine):
    def __init__(self, model_dir, spec) -> None:
        super().__init__(model_dir, spec)
        repo = (model_dir / spec.get("engine_repo", "")).resolve()
        if not (repo / "GPT_SoVITS").is_dir():
            raise FileNotFoundError(f"GPT-SoVITS 코드 폴더가 없습니다: {repo} (model.json의 engine_repo 확인)")

        # GPT-SoVITS는 저장소 루트 기준 상대 경로로 사전 학습 모델을 찾는다
        for p in (repo, repo / "GPT_SoVITS"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        os.chdir(repo)

        from TTS_infer_pack.TTS import TTS, TTS_Config  # type: ignore[import-not-found]

        config = TTS_Config(str(repo / "GPT_SoVITS" / "configs" / "tts_infer.yaml"))
        config.device = spec.get("device", "cpu")
        config.is_half = False  # CPU는 반정밀도를 못 씀
        self.tts = TTS(config)
        # gpt·sovits를 비우면 tts_infer.yaml의 사전 학습 모델을 그대로 쓴다 (2단계 "말하기 먼저")
        if gpt := self.file("gpt", required=False):
            self.tts.init_t2s_weights(str(gpt))
        if sovits := self.file("sovits", required=False):
            self.tts.init_vits_weights(str(sovits))

        self.lang = spec.get("language", "ko")
        self.ref_audio = str(self.file("ref_audio"))
        self.ref_text = spec.get("ref_text", "")

    def speak(self, text: str) -> Audio | None:
        import numpy as np

        inputs = {
            "text": text,
            "text_lang": self.lang,
            "ref_audio_path": self.ref_audio,
            "prompt_text": self.ref_text,
            "prompt_lang": self.lang,
            "text_split_method": "cut5",  # 문장 부호로 나누기
            "batch_size": 1,
            "speed_factor": float(self.spec.get("speed", 1.0)),
            "streaming_mode": False,
        }
        chunks, sr = [], 32000
        for sr, audio in self.tts.run(inputs):
            chunks.append(audio)
        if not chunks:
            raise RuntimeError("GPT-SoVITS가 소리를 만들지 않았습니다")
        return Audio(sr, np.concatenate(chunks))

    def stop(self) -> None:
        stop = getattr(self.tts, "stop", None)
        if callable(stop):
            stop()
