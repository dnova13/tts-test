"""학습 워커. 대기 중인 작업을 먼저 올라온 순서로 하나씩 학습한다 (GPU 하나 = 동시에 하나).

한 작업:
  1. tts-train/prepare_data.py     upload/ → work/prepared/gptsovits (모노, 32kHz, 학습 목록)
  2. tts-train/train_gptsovits.py  학습 → work/model/ → model.zip
  두 명령의 '@progress' 줄을 읽어 진행 상황을 작업 목록에 적는다. 나머지 출력은 train.log로.

학습은 별도 프로세스로 돌린다:
  - GPT-SoVITS 가상환경(TTS_TRAIN_PYTHON)에서 돌고, 끝나면 GPU 메모리가 확실히 비워진다
  - 학습이 죽어도 워커는 살아서 다음 작업으로 간다
  - 취소하면 그 프로세스를 끝낸다

실행:
  export TTS_TRAIN_PYTHON=/path/to/gptsovits/python
  python worker.py
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import db
import settings
import storage

POLL_SEC = 3          # 대기 작업이 없을 때 다시 볼 간격
CANCEL_CHECK_SEC = 2  # 학습 중 취소 요청을 확인하는 간격
CLEANUP_EVERY_SEC = 3600
VOICE = "voice"       # 학습 안에서 쓰는 이름. 작업 폴더가 따로라 모두 같아도 된다

STEP_LABELS = {
    "check": "녹음 검사", "split": "긴 녹음 나누기", "convert": "녹음 변환", "start": "학습 준비",
    "1A": "글 특징", "1B": "소리 특징", "1C": "소리 토큰",
    "sovits": "SoVITS 학습", "gpt": "GPT 학습", "export": "모델 묶기", "done": "마무리",
}


# 단계별 전체 진행률 구간 (%). 윈도우 RTX 5070 기록(준비 45초, SoVITS 2분, GPT 50초)을 바탕으로 한 대략값.
# SoVITS·GPT는 안쪽 진행(frac)을 받아 구간 안에서 움직이고, 나머지 단계는 시작할 때 구간 앞으로 간다.
STEP_RANGES = {
    "check": (0, 1), "split": (1, 8), "convert": (8, 10), "start": (10, 11),
    "1A": (11, 13), "1B": (13, 16), "1C": (16, 18), "sovits": (18, 70), "gpt": (70, 95),
    "export": (95, 99), "done": (99, 99),
}


def percent_for(step: str, frac: float | None) -> float | None:
    if step not in STEP_RANGES:
        return None
    lo, hi = STEP_RANGES[step]
    return round(lo + (hi - lo) * (frac or 0.0), 1)


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


class Canceled(Exception):
    pass


class StepFailed(Exception):
    pass


def commands(job: dict) -> list[list[str]]:
    job_id = job["id"]
    py, train = settings.TRAIN_PYTHON, settings.TRAIN_DIR
    work = storage.work_dir(job_id)
    return [
        [py, "-u", str(train / "prepare_data.py"), "--data", str(storage.upload_dir(job_id)),
         "--speaker", VOICE, "--work", str(work / "prepared"), "--engine", "gptsovits",
         "--language", job["language"], "--progress", "json"],
        [py, "-u", str(train / "train_gptsovits.py"), "--voice", VOICE, "--python", py,
         "--prepared", str(work / "prepared" / "gptsovits"), "--work", str(work / "train"),
         "--out", str(work / "model"), "--zip", str(storage.model_zip(job_id)),
         "--sovits-epochs", str(settings.SOVITS_EPOCHS), "--gpt-epochs", str(settings.GPT_EPOCHS),
         "--batch", str(settings.BATCH), "--progress", "json"],
    ]


def run_step(job_id: str, cmd: list[str], logf) -> None:
    """명령 하나를 돌린다. 진행 줄은 작업 목록에, 전부는 train.log에. 취소 요청이 오면 끝낸다."""
    logf.write(f"\n$ {' '.join(cmd)}\n")
    logf.flush()
    popen_kw = {"start_new_session": True} if os.name == "posix" else \
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}  # type: ignore[attr-defined]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", bufsize=1,
                            env={**os.environ, "PYTHONUNBUFFERED": "1"}, **popen_kw)
    tail: deque[str] = deque(maxlen=200)

    def read() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            logf.write(line)
            logf.flush()
            tail.append(line)
            if line.startswith("@progress "):
                try:
                    info = json.loads(line[len("@progress "):])
                except json.JSONDecodeError:
                    continue
                step = info.get("step", "")
                detail = info.get("label") or STEP_LABELS.get(step, "")
                if "epoch" in info:
                    detail += f" {info['epoch']}/{info['epochs']}회"
                elif "epochs" in info:
                    detail += f" ({info['epochs']}회)"
                fields = {"step": step, "detail": detail}
                pct = percent_for(step, info.get("frac"))
                if pct is not None:
                    fields["percent"] = pct
                db.update(job_id, **fields)
                if info.get("warnings") and step != "check":  # 나누기에서 뺀 조각 등 (올릴 때 경고는 이미 있음)
                    db.add_warnings(job_id, info["warnings"])

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        while proc.poll() is None:
            if db.is_cancel_requested(job_id):
                kill(proc)
                reader.join(timeout=10)
                raise Canceled()
            time.sleep(CANCEL_CHECK_SEC)
    except KeyboardInterrupt:
        # 워커가 멈추면 학습도 멈춘다 (따로 떼어 둔 프로세스라 그냥 두면 계속 GPU를 씀)
        kill(proc)
        raise
    reader.join(timeout=10)
    if proc.returncode != 0:
        reason = storage.last_error("".join(tail)) or f"종료 코드 {proc.returncode}"
        raise StepFailed(reason)


def kill(proc: subprocess.Popen) -> None:
    """학습 프로세스와 그 자식(GPT-SoVITS 단계들)까지 끝낸다."""
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.send_signal(signal.CTRL_BREAK_EVENT)  # type: ignore[attr-defined]
        proc.wait(timeout=20)
    except (subprocess.TimeoutExpired, ProcessLookupError):
        if os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            proc.kill()


def run_job(job: dict) -> None:
    job_id = job["id"]
    log(f"시작 {job_id} ({job['name']}, {job['language']}, {job['clips']}개 {job['seconds']}초, "
        f"{job['attempts'] + 1}번째 시도)")
    # 이전 시도의 중간물은 버리고 처음부터 (GPT-SoVITS 이어서 학습은 불안정)
    storage.remove(storage.work_dir(job_id))
    storage.remove(storage.model_zip(job_id))
    storage.remove(storage.preview_dir(job_id))
    started = time.time()
    with storage.log_path(job_id).open("a", encoding="utf-8") as logf:
        logf.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} 시작 =====\n")
        try:
            for cmd in commands(job):
                run_step(job_id, cmd, logf)
            if not storage.model_zip(job_id).exists():
                raise StepFailed("모델 zip이 만들어지지 않았습니다")
        except Canceled:
            db.update(job_id, status="canceled", finished=time.time())
            storage.remove(storage.upload_dir(job_id))  # 목소리 원본은 남기지 않는다
            storage.remove(storage.work_dir(job_id))
            storage.remove(storage.model_zip(job_id))
            log(f"취소 {job_id}")
            return
        except StepFailed as e:
            db.update(job_id, status="failed", error=str(e), finished=time.time())
            log(f"실패 {job_id}: {e}")
            return  # 실패한 작업은 원인을 보려고 중간물을 남긴다 (삭제하면 같이 지워짐)
        except Exception as e:  # noqa: BLE001 - 워커는 죽지 않고 다음 작업으로
            db.update(job_id, status="failed", error=f"워커 오류: {type(e).__name__}: {e}", finished=time.time())
            log(f"워커 오류 {job_id}: {e!r}")
            return
        logf.write(f"===== 완료 ({time.time() - started:.0f}초) =====\n")

    db.update(job_id, status="done", step="done", detail=f"완료 ({time.time() - started:.0f}초)", percent=100,
              finished=time.time())
    if not settings.KEEP_WORK:
        # 목소리 원본과 수 GB 중간물은 지우고 모델 zip만 남긴다
        storage.remove(storage.upload_dir(job_id))
        storage.remove(storage.work_dir(job_id))
    log(f"완료 {job_id} ({time.time() - started:.0f}초)")


def gpu_available() -> bool:
    code = "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"
    return subprocess.run([settings.TRAIN_PYTHON, "-c", code], capture_output=True).returncode == 0


def cleanup_expired() -> None:
    if settings.MODEL_KEEP_DAYS <= 0:
        return
    cutoff = time.time() - settings.MODEL_KEEP_DAYS * 86400
    for job_id in db.expired_before(cutoff):
        storage.remove(storage.model_zip(job_id))
        storage.remove(storage.preview_dir(job_id))
        db.update(job_id, status="expired")
        log(f"보관 기간 지남 {job_id}")


def main() -> None:
    if not Path(settings.TRAIN_PYTHON).exists():
        sys.exit(f"[오류] TTS_TRAIN_PYTHON이 없습니다: {settings.TRAIN_PYTHON}")
    if not settings.ALLOW_CPU and not gpu_available():
        # 도커에서 GPU를 넘겨주지 않으면 오류 없이 CPU로 아주 느리게 학습한다. 그 사고를 막는다
        sys.exit("[오류] 학습 Python에서 GPU(CUDA)가 안 보입니다. 드라이버·NVIDIA Container Toolkit·compose의 GPU 설정을 확인하세요 "
                 "(GPU 없이 시험하려면 TTS_ALLOW_CPU=1)")
    db.init()
    recovered = db.recover_interrupted()
    if recovered:
        log(f"도중에 멈췄던 작업 {len(recovered)}개를 다시 처리합니다")
    log(f"워커 시작. 저장소 {settings.HOME}, 학습 Python {settings.TRAIN_PYTHON}")

    stop = {"now": False}

    def on_signal(signum, _frame) -> None:
        # 학습 중이면 그 작업을 끝까지 하지 않고 멈춘다. 다음 시작 때 recover_interrupted가 다시 대기로 돌린다
        log("멈춤 신호를 받았습니다")
        stop["now"] = True
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_signal)
    last_cleanup = 0.0
    try:
        while not stop["now"]:
            if time.time() - last_cleanup > CLEANUP_EVERY_SEC:
                cleanup_expired()
                last_cleanup = time.time()
            job = db.claim_next()
            if job is None:
                time.sleep(POLL_SEC)
                continue
            run_job(job)
    except KeyboardInterrupt:
        log("워커를 멈춥니다")


if __name__ == "__main__":
    main()
