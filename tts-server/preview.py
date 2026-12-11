"""들어보기 서비스. 완성된 모델로 문장을 읽어 wav로 돌려준다 (웹 화면의 '들어보기').

api.py만 이 서비스를 부른다. 서버 밖에 열지 않는다 (도커 내부망 / 127.0.0.1).
실행 앱(tts-speak)의 엔진 코드를 그대로 쓴다. 그래서 서버에서 들은 소리와 앱에서 들을 소리가 같다.

  - 모델은 하나만 메모리에 둔다. 다른 작업을 들어보면 바꿔 불러온다 (처음 한 번 10~30초).
  - 한 번에 하나씩 읽는다 (잠금).
  - 장치는 TTS_PREVIEW_DEVICE (기본 cpu: 학습이 쓰는 GPU 메모리와 부딪히지 않게)

실행:
  uvicorn preview:app --host 127.0.0.1 --port 8100
"""

from __future__ import annotations

import gc
import importlib
import io
import sys
import threading
import time
import uuid
import wave
import zipfile

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

import settings
import storage

sys.path.insert(0, str(settings.SPEAK_DIR))  # tts-speak의 engines, audio
from audio import to_int16  # noqa: E402
from engines import ENGINES, read_spec  # noqa: E402

app = FastAPI(title="tts-preview", docs_url=None, redoc_url=None, openapi_url=None)
lock = threading.Lock()
current: dict = {"job": None, "engine": None}


class SpeakIn(BaseModel):
    job_id: str
    text: str
    lang: str | None = None  # 읽을 글의 언어 (api가 확인해서 넘긴다). 없으면 모델 언어


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def unpack(job_id: str):
    """model.zip을 작업 폴더 안 preview/ 에 푼다 (이미 풀었으면 그대로). 평평한 파일만 받는다."""
    dst = storage.preview_dir(job_id)
    if (dst / "model.json").exists():
        return dst
    src = storage.model_zip(job_id)
    if not src.exists():
        raise HTTPException(404, "모델 zip이 없습니다 (만료되었거나 지워짐)")
    tmp = dst.with_name(dst.name + ".part")
    storage.remove(tmp)
    tmp.mkdir(parents=True)
    with zipfile.ZipFile(src) as z:
        for m in z.infolist():
            if m.is_dir() or "/" in m.filename or "\\" in m.filename or m.filename.startswith("."):
                continue  # 학습 도구는 평평하게 묶는다. 다른 모양은 무시
            (tmp / m.filename).write_bytes(z.read(m))
    storage.remove(dst)
    tmp.replace(dst)
    return dst


def engine_for(job_id: str):
    if current["job"] == job_id:
        return current["engine"]
    model_dir = unpack(job_id)
    current["job"], current["engine"] = None, None
    gc.collect()  # 앞 모델의 메모리를 먼저 놓는다
    spec = read_spec(model_dir)
    spec["device"] = settings.PREVIEW_DEVICE
    started = time.time()
    module_name, class_name = ENGINES[spec["engine"]]  # 장치를 바꾼 spec으로 직접 만든다
    eng = getattr(importlib.import_module(module_name), class_name)(model_dir.resolve(), spec)
    log(f"모델 불러옴 {job_id} ({time.time() - started:.1f}초, {settings.PREVIEW_DEVICE})")
    current["job"], current["engine"] = job_id, eng
    return eng


def to_wav(audio) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(audio.sample_rate)
        w.writeframes(to_int16(audio.samples).tobytes())
    return buf.getvalue()


@app.get("/health")
def health() -> dict:
    return {"ok": True, "loaded": current["job"]}


@app.post("/speak")
def speak(req: SpeakIn) -> Response:
    try:
        job_id = str(uuid.UUID(req.job_id))
    except ValueError:
        raise HTTPException(400, "작업 ID가 올바르지 않습니다") from None
    text = " ".join(req.text.split())
    if not text or len(text) > settings.PREVIEW_MAX_CHARS:
        raise HTTPException(400, f"문장은 1~{settings.PREVIEW_MAX_CHARS}자")
    if req.lang is not None and req.lang not in settings.LANGUAGES:
        raise HTTPException(400, "지원하지 않는 언어입니다")
    if not lock.acquire(timeout=120):
        raise HTTPException(503, "다른 들어보기를 처리 중입니다. 잠시 뒤에 다시 하세요")
    try:
        eng = engine_for(job_id)
        started = time.time()
        audio = eng.speak(text, req.lang)
        took = time.time() - started
        log(f"읽음 {job_id} {req.lang or '-'} {len(text)}자 → {audio.seconds:.1f}초 소리, {took:.1f}초 걸림")
        return Response(to_wav(audio), media_type="audio/wav",
                        headers={"X-Audio-Seconds": f"{audio.seconds:.2f}", "X-Took-Seconds": f"{took:.2f}"})
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001  모델이 깨졌거나 엔진 오류: 메모리를 비우고 이유를 돌려준다
        log(f"실패 {job_id}: {e!r}")
        current["job"], current["engine"] = None, None
        gc.collect()
        raise HTTPException(500, f"읽기 실패: {e}") from None
    finally:
        lock.release()
