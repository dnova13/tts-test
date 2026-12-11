"""서버 설정. 전부 환경 변수로 받는다.
인증은 없다. 앞에서 VPN(Tailscale) 또는 Cloudflare Access가 막는다.

  TTS_HOME             작업 목록·업로드·모델을 둘 곳 (기본: tts-server/var, 리눅스 서버는 /srv/tts 권장)
  TTS_TRAIN_PYTHON     GPT-SoVITS가 설치된 Python (기본: 지금 Python)
  TTS_MAX_UPLOAD_MB    업로드 한 번 최대 크기 (기본 500)
  TTS_MIN_TOTAL_SEC    녹음 합계 최소 초 (기본 5, 품질을 바라면 60 이상)
  TTS_SOVITS_EPOCHS    SoVITS 학습 횟수 (기본 8)
  TTS_GPT_EPOCHS       GPT 학습 횟수 (기본 15)
  TTS_BATCH            한 번에 넣는 양 (기본 4, GPU 6GB면 2)
  TTS_KEEP_WORK        1이면 완료 뒤에도 업로드 원본·중간물을 남긴다 (디버깅용, 기본 0)
  TTS_MODEL_KEEP_DAYS  완성 모델 zip 보관 일수 (기본 30, 0이면 계속 보관)
  TTS_ALLOW_CPU        1이면 GPU 없이도 워커를 시작한다 (맥 시험용. 기본은 GPU가 없으면 멈춤)
  TTS_PREVIEW_URL      들어보기 서비스 주소 (기본 http://127.0.0.1:8100, 도커는 http://preview:8100)
  TTS_PREVIEW_DEVICE   들어보기 장치 (기본 cpu. GPU 메모리가 넉넉하면 cuda)
  TTS_PREVIEW_MAX_CHARS 들어보기 문장 최대 글자 수 (기본 200)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRAIN_DIR = ROOT.parent / "tts-train"
SPEAK_DIR = ROOT.parent / "tts-speak"   # 들어보기가 실행 앱의 엔진 코드를 그대로 쓴다


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


HOME = Path(os.environ.get("TTS_HOME", ROOT / "var")).resolve()
DB_PATH = HOME / "jobs.db"
JOBS_DIR = HOME / "jobs"
TRAIN_PYTHON = os.environ.get("TTS_TRAIN_PYTHON", sys.executable)
MAX_UPLOAD_BYTES = _int("TTS_MAX_UPLOAD_MB", 500) * 1024 * 1024
MAX_UNZIPPED_BYTES = MAX_UPLOAD_BYTES * 4   # zip 폭탄 방지 (풀린 크기 상한)
MAX_FILES = 2000
MIN_TOTAL_SEC = float(os.environ.get("TTS_MIN_TOTAL_SEC", 5))
SOVITS_EPOCHS = _int("TTS_SOVITS_EPOCHS", 8)
GPT_EPOCHS = _int("TTS_GPT_EPOCHS", 15)
BATCH = _int("TTS_BATCH", 4)
KEEP_WORK = os.environ.get("TTS_KEEP_WORK", "0") == "1"
MODEL_KEEP_DAYS = _int("TTS_MODEL_KEEP_DAYS", 30)
ALLOW_CPU = os.environ.get("TTS_ALLOW_CPU", "0") == "1"
PREVIEW_URL = os.environ.get("TTS_PREVIEW_URL", "http://127.0.0.1:8100").rstrip("/")
PREVIEW_DEVICE = os.environ.get("TTS_PREVIEW_DEVICE", "cpu")
PREVIEW_MAX_CHARS = _int("TTS_PREVIEW_MAX_CHARS", 200)
MAX_ATTEMPTS = 3          # 서버가 학습 도중 꺼졌을 때 다시 시도하는 횟수
AUDIO_EXTS = {".wav", ".m4a", ".mp3", ".flac", ".ogg"}
OWNER = "me"              # 지금은 혼자 쓴다. 공개할 때 로그인 사용자 ID로 바꾼다
# 학습·읽기 언어 (GPT-SoVITS 언어 코드 → 화면 이름). 화면에 이 순서로 보인다. 섞인 언어 자동 판별(auto)은 쓰지 않는다
LANGUAGES = {"ko": "한국어", "ja": "일본어", "en": "영어"}
