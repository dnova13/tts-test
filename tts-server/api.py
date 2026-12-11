"""TTS 학습 서버 API (FastAPI). 업로드·검사·작업 등록·상태·다운로드만 하고 바로 응답한다.
학습은 worker.py가 따로 한다. 그래서 화면을 닫아도 학습은 계속된다.

서버 자체에는 인증이 없다. 앞에서 VPN(Tailscale) 또는 Cloudflare Access가 막는다.
API는 127.0.0.1에서만 받고, 밖에서는 그 둘 중 하나를 거쳐서만 들어온다.
  uvicorn api:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel

import db
import settings
import storage

db.init()
settings.JOBS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="tts-server", docs_url=None, redoc_url=None, openapi_url=None)  # 공개 문서 페이지는 끔

STATUS_KO = {"queued": "대기", "running": "학습 중", "done": "완료", "failed": "실패",
             "canceled": "취소", "expired": "만료"}


def public(job: dict) -> dict:
    """화면에 줄 정보만 (내부 경로 등은 빼고)."""
    return {
        "id": job["id"], "name": job["name"], "status": job["status"],
        "status_ko": STATUS_KO.get(job["status"], job["status"]),
        "step": job["step"], "detail": job["detail"], "error": job["error"],
        "warnings": [w for w in job["warnings"].split("\n") if w],
        "clips": job["clips"], "seconds": job["seconds"], "ahead": job["ahead"],
        "language": job["language"], "language_ko": settings.LANGUAGES.get(job["language"], job["language"]),
        "percent": job["percent"], "eta_sec": eta(job),
        "estimate_sec": int(estimate_total(job["seconds"])) if job["status"] == "queued" else None,
        "wait_sec": None,
        "cancel_requested": bool(job["cancel"]),
        "created": job["created"], "started": job["started"], "finished": job["finished"],
        "download": job["status"] == "done",
    }


# 이 서버에 완료 기록이 없을 때 쓰는 값: 윈도우 RTX 5070 (녹음 57.7초 → 약 4분, 기본 학습 횟수)
FALLBACK_BASE_SEC, FALLBACK_PER_AUDIO_SEC = 60.0, 3.2


def estimate_total(seconds: float) -> float:
    """작업 하나의 예상 학습 시간 (초). 최근 완료 작업들의 '녹음 1초당 학습 시간' 중앙값으로 계산한다."""
    ratios = sorted((r["finished"] - r["started"]) / r["seconds"] for r in db.recent_done())
    if ratios:
        return ratios[len(ratios) // 2] * seconds
    return FALLBACK_BASE_SEC + FALLBACK_PER_AUDIO_SEC * seconds


def eta(job: dict) -> int | None:
    """학습 중인 작업의 남은 시간 대략값 (초).
    20% 전에는 예상 학습 시간에서 지난 시간을 빼고, 그 뒤에는 진행률로 계산한다 (앞 단계는 진행률이 고르지 않음)."""
    if job["status"] != "running" or not job["started"]:
        return None
    elapsed = time.time() - job["started"]
    if job["percent"] < 20:
        return int(max(60.0, estimate_total(job["seconds"]) - elapsed))  # 예상보다 오래 걸려도 '곧'으로 둔다
    return int(elapsed * (100 - job["percent"]) / job["percent"])


def clean_name(name: str) -> str:
    name = " ".join(name.split())[:60]
    return name or time.strftime("voice-%m%d-%H%M")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (settings.ROOT / "web" / "index.html").read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.get("/languages")
def languages() -> list[dict]:
    """고를 수 있는 언어 (화면에 보일 순서)."""
    return [{"code": k, "name": v} for k, v in settings.LANGUAGES.items()]


def check_language(code: str) -> str:
    if code not in settings.LANGUAGES:
        raise HTTPException(400, f"언어는 {', '.join(settings.LANGUAGES)} 중 하나입니다")
    return code


@app.post("/jobs")
def create_job(
    name: str = Form(default=""),
    language: str = Form(default="ko"),
    archive: UploadFile | None = File(default=None),
    files: list[UploadFile] = File(default=[]),
    texts: list[str] = Form(default=[]),
) -> dict:
    """zip 하나(archive) 또는 소리 파일들(files) + 문장들(texts, 같은 순서)을 받는다.
    language: 녹음 언어 (ko, ja, en). 한 작업은 한 언어로만 학습한다."""
    check_language(language)
    job_id = str(uuid.uuid4())
    storage.job_dir(job_id).mkdir(parents=True)
    try:
        if archive is not None and archive.filename:
            if files:
                raise storage.UploadError("zip과 파일을 같이 올릴 수 없습니다. 하나만 고르세요")
            storage.save_zip(job_id, archive.file)
            label = name or Path(archive.filename).stem
        else:
            storage.save_files(job_id, [(f.filename or "", f.file) for f in files], texts)
            label = name
        summary = storage.validate(job_id)
    except storage.UploadError as e:
        storage.remove(storage.job_dir(job_id))
        raise HTTPException(400, str(e)) from e
    except Exception:
        storage.remove(storage.job_dir(job_id))
        raise
    db.create(job_id, clean_name(label), summary["clips"], summary["seconds"], "\n".join(summary["warnings"]),
              language)
    return public(db.get(job_id))


@app.get("/jobs")
def list_jobs() -> list[dict]:
    jobs = [public(j) for j in db.list_jobs()]
    # 대기 작업의 시작까지 남은 시간: 먼저 올라온 순서대로 (학습 중 남은 시간 + 앞 대기 작업들의 예상 시간)
    wait = 0
    for j in sorted(jobs, key=lambda x: x["created"]):
        if j["status"] == "running":
            wait += j["eta_sec"] or 0
        elif j["status"] == "queued":
            j["wait_sec"] = wait
            wait += j["estimate_sec"] or 0
    return jobs


def must_get(job_id: str) -> dict:
    try:
        uuid.UUID(job_id)
    except ValueError:
        raise HTTPException(404, "작업이 없습니다") from None
    job = db.get(job_id)
    if job is None:
        raise HTTPException(404, "작업이 없습니다")
    return job


@app.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    return public(must_get(job_id))


@app.get("/jobs/{job_id}/log")
def get_log(job_id: str, lines: int = 200) -> dict:
    """학습 기록 끝부분 (실패 이유를 자세히 볼 때)."""
    must_get(job_id)
    path = storage.log_path(job_id)
    text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
    return {"log": "\n".join(text.splitlines()[-max(1, min(lines, 2000)):])}


@app.get("/jobs/{job_id}/model")
def download(job_id: str) -> FileResponse:
    job = must_get(job_id)
    path = storage.model_zip(job_id)
    if job["status"] != "done" or not path.exists():
        raise HTTPException(409, "아직 완료되지 않았습니다")
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in job["name"]) or "voice"
    return FileResponse(path, media_type="application/zip", filename=f"{safe}.zip")


class SpeakIn(BaseModel):
    text: str
    lang: str | None = None  # 읽을 글의 언어. 없으면 학습한 언어


@app.post("/jobs/{job_id}/speak")
def speak(job_id: str, body: SpeakIn) -> Response:
    """완성된 모델로 문장을 읽어 wav로 돌려준다. 실제로 읽는 건 들어보기 서비스(preview.py)."""
    job = must_get(job_id)
    if job["status"] != "done" or not storage.model_zip(job_id).exists():
        raise HTTPException(409, "완료된 작업만 들어볼 수 있습니다")
    text = " ".join(body.text.split())
    if not text or len(text) > settings.PREVIEW_MAX_CHARS:
        raise HTTPException(400, f"문장은 1~{settings.PREVIEW_MAX_CHARS}자로 넣으세요")
    lang = check_language(body.lang) if body.lang else job["language"]
    req = urllib.request.Request(
        f"{settings.PREVIEW_URL}/speak", method="POST",
        data=json.dumps({"job_id": job_id, "text": text, "lang": lang}).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:  # 처음엔 모델 불러오기로 오래 걸림
            headers = {k: v for k, v in r.headers.items() if k.lower().startswith("x-")}
            return Response(r.read(), media_type="audio/wav", headers=headers)
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read()).get("detail", e.reason)
        except Exception:  # noqa: BLE001
            detail = e.reason
        raise HTTPException(e.code, detail) from None
    except OSError:
        raise HTTPException(503, "들어보기 서비스가 꺼져 있습니다 (preview)") from None


@app.delete("/jobs/{job_id}")
def delete_job(job_id: str) -> dict:
    """대기 중이면 취소, 학습 중이면 워커에게 취소 요청, 끝난 작업이면 파일과 기록을 지운다."""
    job = must_get(job_id)
    if job["status"] == "queued":
        db.update(job_id, status="canceled", cancel=1, finished=time.time())
        storage.remove(storage.upload_dir(job_id))
        return {"result": "canceled"}
    if job["status"] == "running":
        db.update(job_id, cancel=1)  # 워커가 몇 초 안에 학습을 멈춘다
        return {"result": "cancel_requested"}
    storage.remove(storage.job_dir(job_id))
    db.delete(job_id)
    return {"result": "deleted"}
