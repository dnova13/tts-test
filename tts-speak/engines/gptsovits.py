"""GPT-SoVITS 엔진 (PyTorch, CPU).

필요한 것:
- GPT-SoVITS 코드 폴더 (model.json의 engine_repo, 없으면 TTS_GPTSOVITS_REPO 또는 tts-train/engines/GPT-SoVITS)
- 그 폴더의 설치(requirements)와 사전 학습 모델(pretrained_models)
- 모델 폴더: GPT 가중치(.ckpt), SoVITS 가중치(.pth), 참고 음성(.wav)과 그 문장

model.json 예:
{
  "engine": "gptsovits",
  "engine_repo": "../../../tts-train/engines/GPT-SoVITS",
  "language": "ko",              ← 참고 음성(학습 녹음)의 언어. ko, ja, en
  "gpt": "myvoice-e15.ckpt",
  "sovits": "myvoice_e8.pth",
  "ref_audio": "ref.wav",
  "ref_text": "참고 음성에서 말한 문장",
  "device": "cpu"
}
gpt·sovits를 빼면 GPT-SoVITS 기본 사전 학습 모델(v2)로 참고 음성을 흉내 낸다.

읽을 글의 언어는 따로 줄 수 있다 (speak(text, lang="ko")). 일본어로 학습한 목소리로 한국어를 읽게 하는 식.
목소리는 그대로지만, 학습하지 않은 언어는 억양·발음이 덜 자연스럽다.

GPT-SoVITS의 TTS_infer_pack(공식 api_v2.py가 쓰는 것)을 같은 프로세스에서 부른다.
아직 실제 모델로 시험하지 않았다. 버전에 따라 함수 이름이 다를 수 있다.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from .base import Audio, Engine

# tts-speak/engines/gptsovits.py → tts-test/tts-train/engines/GPT-SoVITS
DEFAULT_REPO = Path(__file__).resolve().parents[2] / "tts-train" / "engines" / "GPT-SoVITS"


REF_MAX_SEC = 9.9  # GPT-SoVITS는 참고 음성이 3~10초(16kHz 160000 샘플 미만)여야 한다


def _fit_ref(path: Path) -> str:
    """참고 음성이 10초를 넘으면 앞 REF_MAX_SEC초만 잘라 임시 폴더에 두고 그 경로를 쓴다.
    긴 녹음을 나눈 조각은 12초까지 나올 수 있다. 문장(ref_text)은 그대로라 끝부분이 조금 어긋날 수 있다."""
    import soundfile as sf

    info = sf.info(str(path))
    if info.duration <= REF_MAX_SEC:
        return str(path)
    import hashlib
    import tempfile

    key = hashlib.sha1(f"{path.resolve()}:{path.stat().st_mtime_ns}".encode()).hexdigest()[:12]
    dst = Path(tempfile.gettempdir()) / f"tts-ref-{key}.wav"
    if not dst.exists():
        data, sr = sf.read(str(path), frames=int(REF_MAX_SEC * info.samplerate), always_2d=False)
        sf.write(str(dst), data, sr)
    print(f"[참고 음성] {info.duration:.2f}초 → 앞 {REF_MAX_SEC}초만 씀 (엔진 제한 10초)", file=sys.stderr)
    return str(dst)


def _load_with_soundfile(path, *args, **kwargs):
    """torchaudio.load 대신: wav를 soundfile로 읽어 같은 모양((채널, 샘플) float32, 샘플레이트)으로 돌려준다.

    torchaudio 2.9+의 load는 torchcodec(ffmpeg)을 쓰는데, 윈도우에서 GUI 작업 스레드(QThread)로 부르면
    torchcodec 연산이 돌려준 텐서를 정리하다 GIL 교착으로 멈춘다 (2026-12-09 확인, 화면 스레드까지 멈춤).
    참고 음성은 wav라 ffmpeg가 필요 없다. 덤으로 실행 앱은 ffmpeg 없이도 돈다.
    """
    import soundfile as sf
    import torch

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)  # (샘플, 채널)
    return torch.from_numpy(data.T.copy()), sr


class GptSovitsEngine(Engine):
    @staticmethod
    def find_repo(model_dir, spec) -> Path:
        """GPT-SoVITS 코드 폴더. 서버에서 받은 모델 zip에는 engine_repo가 없으므로 이 컴퓨터의 위치를 쓴다.

        순서: model.json의 engine_repo → 환경 변수 TTS_GPTSOVITS_REPO → tts-train/engines/GPT-SoVITS
        """
        if spec.get("engine_repo"):
            repo = (model_dir / spec["engine_repo"]).resolve()
        elif os.environ.get("TTS_GPTSOVITS_REPO"):
            repo = Path(os.environ["TTS_GPTSOVITS_REPO"]).resolve()
        else:
            repo = DEFAULT_REPO
        if not (repo / "GPT_SoVITS").is_dir():
            raise FileNotFoundError(
                f"GPT-SoVITS 코드 폴더가 없습니다: {repo} (model.json의 engine_repo 또는 TTS_GPTSOVITS_REPO 확인)")
        return repo

    def __init__(self, model_dir, spec) -> None:
        super().__init__(model_dir, spec)
        repo = self.find_repo(model_dir, spec)

        # GPT-SoVITS는 저장소 루트 기준 상대 경로로 사전 학습 모델을 찾는다
        for p in (repo, repo / "GPT_SoVITS"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        os.chdir(repo)

        import torchaudio

        torchaudio.load = _load_with_soundfile  # TTS.py가 참고 음성을 읽을 때 쓴다 (위 함수 설명)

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
        self.ref_audio = _fit_ref(self.file("ref_audio"))
        self.ref_text = spec.get("ref_text", "")

    def speak(self, text: str, lang: str | None = None) -> Audio | None:
        import numpy as np

        inputs = {
            "text": text,
            "text_lang": lang or self.lang,  # 읽을 글의 언어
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
