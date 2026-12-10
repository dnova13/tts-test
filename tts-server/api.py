"""TTS 학습 서버 API (FastAPI). 업로드·검사·작업 등록·상태·다운로드만 하고 바로 응답한다.
학습은 worker.py가 따로 한다. 그래서 화면을 닫아도 학습은 계속된다.

서버 자체에는 인증이 없다. 앞에서 VPN(Tailscale) 또는 Cloudflare Access가 막는다.
API는 127.0.0.1에서만 받고, 밖에서는 그 둘 중 하나를 거쳐서만 들어온다.
  uvicorn api:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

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
        "cancel_requested": bool(job["cancel"]),
        "created": job["created"], "started": job["started"], "finished": job["finished"],
        "download": job["status"] == "done",
    }


def clean_name(name: str) -> str:
    name = " ".join(name.split())[:60]
    return name or time.strftime("voice-%m%d-%H%M")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (settings.ROOT / "web" / "index.html").read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.post("/jobs")
def create_job(
    name: str = Form(default=""),
    archive: UploadFile | None = File(default=None),
    files: list[UploadFile] = File(default=[]),
    texts: list[str] = Form(default=[]),
) -> dict:
    """zip 하나(archive) 또는 소리 파일들(files) + 문장들(texts, 같은 순서)을 받는다."""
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
    db.create(job_id, clean_name(label), summary["clips"], summary["seconds"], "\n".join(summary["warnings"]))
    return public(db.get(job_id))


@app.get("/jobs")
def list_jobs() -> list[dict]:
    return [public(j) for j in db.list_jobs()]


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
