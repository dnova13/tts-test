"""작업 폴더와 업로드 처리. 모든 파일은 작업 폴더 안에만 쓴다.

jobs/<작업ID>/
  upload/      올린 원본: metadata.csv + wavs/
  work/        정리한 데이터, 학습 중간물, 모델 폴더 (완료 뒤 지움)
  train.log    학습 기록 (실패 이유를 볼 때)
  model.zip    완성 모델 (다운로드 대상)
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path, PurePosixPath
from typing import BinaryIO

import settings

CHUNK = 1024 * 1024
SAFE_NAME = re.compile(r"^[\w\-. ()]+$")  # 파일 이름에 허용하는 글자 (한글 포함 \w)


class UploadError(ValueError):
    """사용자에게 그대로 보여 줄 업로드 오류."""


def job_dir(job_id: str) -> Path:
    return settings.JOBS_DIR / job_id


def upload_dir(job_id: str) -> Path:
    return job_dir(job_id) / "upload"


def work_dir(job_id: str) -> Path:
    return job_dir(job_id) / "work"


def model_zip(job_id: str) -> Path:
    return job_dir(job_id) / "model.zip"


def preview_dir(job_id: str) -> Path:
    """들어보기용으로 푼 모델 (model.zip을 지울 때 같이 지운다)."""
    return job_dir(job_id) / "preview"


def log_path(job_id: str) -> Path:
    return job_dir(job_id) / "train.log"


def remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink()


def _check_name(name: str) -> str:
    """올린 파일 이름 검사: 폴더·경로 조작 없이 이름만, 소리 파일 확장자만."""
    if not name or name in (".", "..") or not SAFE_NAME.match(name):
        raise UploadError(f"쓸 수 없는 파일 이름입니다: {name!r}")
    if Path(name).suffix.lower() not in settings.AUDIO_EXTS:
        raise UploadError(f"소리 파일만 올릴 수 있습니다 ({', '.join(sorted(settings.AUDIO_EXTS))}): {name}")
    return name


def _copy_limited(src: BinaryIO, dst: Path, budget: list[int], limit: int) -> None:
    """크기 상한을 세면서 복사한다 (budget[0]에 지금까지 쓴 양)."""
    with dst.open("wb") as out:
        while chunk := src.read(CHUNK):
            budget[0] += len(chunk)
            if budget[0] > limit:
                raise UploadError(f"업로드가 너무 큽니다 (최대 {limit // 1024 // 1024}MB)")
            out.write(chunk)


def save_zip(job_id: str, src: BinaryIO) -> None:
    """zip을 받아 upload/에 metadata.csv + wavs/로 푼다.

    허용하는 모양 (맨 위 폴더 하나는 있어도 됨, 예: myvoice/metadata.csv):
      metadata.csv
      wavs/<소리 파일>
    그 밖의 파일(__MACOSX, .DS_Store 등)은 무시한다. 경로 조작(../, 절대 경로)이 있으면 거절한다.
    """
    dest = upload_dir(job_id)
    (dest / "wavs").mkdir(parents=True, exist_ok=True)
    raw = job_dir(job_id) / "upload.zip"
    _copy_limited(src, raw, [0], settings.MAX_UPLOAD_BYTES)
    try:
        with zipfile.ZipFile(raw) as z:
            entries = [i for i in z.infolist() if not i.is_dir()]
            if len(entries) > settings.MAX_FILES:
                raise UploadError(f"zip 안의 파일이 너무 많습니다 (최대 {settings.MAX_FILES}개)")
            parts_list = []
            for info in entries:
                name = info.filename.replace("\\", "/")
                p = PurePosixPath(name)
                if p.is_absolute() or ".." in p.parts or ":" in p.parts[0]:
                    raise UploadError(f"zip 안에 허용하지 않는 경로가 있습니다: {info.filename}")
                if p.parts[0] == "__MACOSX" or p.name.startswith("."):
                    continue
                parts_list.append((info, p.parts))
            # 맨 위 폴더 하나로 싸여 있으면 벗긴다
            tops = {parts[0] for _, parts in parts_list}
            strip = 1 if (len(tops) == 1 and tops != {"wavs"}
                          and all(len(parts) > 1 for _, parts in parts_list)) else 0
            budget = [0]
            found_meta = False
            for info, parts in parts_list:
                rel_parts = parts[strip:]
                if rel_parts == ("metadata.csv",):
                    target = dest / "metadata.csv"
                    found_meta = True
                elif len(rel_parts) == 2 and rel_parts[0] == "wavs":
                    target = dest / "wavs" / _check_name(rel_parts[1])
                else:
                    raise UploadError(f"zip 안에 예상하지 못한 파일이 있습니다: {info.filename} "
                                      "(metadata.csv와 wavs/ 아래 소리 파일만)")
                with z.open(info) as f:
                    _copy_limited(f, target, budget, settings.MAX_UNZIPPED_BYTES)
            if not found_meta:
                raise UploadError("zip에 metadata.csv가 없습니다 (한 줄에 '파일이름|문장')")
    except zipfile.BadZipFile as e:
        raise UploadError("zip 파일을 열 수 없습니다") from e
    finally:
        raw.unlink(missing_ok=True)


def save_files(job_id: str, files: list[tuple[str, BinaryIO]], texts: list[str]) -> None:
    """소리 파일과 문장을 따로 받아 zip과 같은 모양(metadata.csv + wavs/)으로 저장한다."""
    if not files:
        raise UploadError("소리 파일이 없습니다")
    if len(files) != len(texts):
        raise UploadError(f"파일 {len(files)}개와 문장 {len(texts)}개의 수가 다릅니다")
    if len(files) > settings.MAX_FILES:
        raise UploadError(f"파일이 너무 많습니다 (최대 {settings.MAX_FILES}개)")
    dest = upload_dir(job_id)
    (dest / "wavs").mkdir(parents=True, exist_ok=True)
    budget = [0]
    lines, seen = [], set()
    for (name, f), text in zip(files, texts):
        name = _check_name(Path(name.replace("\\", "/")).name)
        text = " ".join(text.split())  # 줄바꿈·연속 공백 정리
        if not text:
            raise UploadError(f"문장이 비었습니다: {name}")
        if "|" in text:
            raise UploadError(f"문장에 '|'를 쓸 수 없습니다: {name}")
        if name in seen:
            raise UploadError(f"같은 파일 이름이 두 번 있습니다: {name}")
        seen.add(name)
        _copy_limited(f, dest / "wavs" / name, budget, settings.MAX_UPLOAD_BYTES)
        lines.append(f"{name}|{text}")
    (dest / "metadata.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate(job_id: str) -> dict:
    """tts-train/prepare_data.py --check 로 검사한다 (학습 때와 같은 기준).
    성공하면 요약 {clips, seconds, warnings}, 실패하면 UploadError."""
    cmd = [settings.TRAIN_PYTHON, str(settings.TRAIN_DIR / "prepare_data.py"),
           "--data", str(upload_dir(job_id)), "--check", "--progress", "json",
           "--min-total", str(settings.MIN_TOTAL_SEC)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise UploadError(last_error(result.stderr + result.stdout) or "녹음 검사에 실패했습니다")
    for line in result.stdout.splitlines():
        if line.startswith("@progress "):
            info = json.loads(line[len("@progress "):])
            if info.get("step") == "check":
                return {k: info[k] for k in ("clips", "seconds", "warnings")}
    raise UploadError("녹음 검사 결과를 읽지 못했습니다")


def last_error(text: str) -> str:
    """출력에서 실패 이유 한 줄: '[오류]' 줄을 먼저, 없으면 마지막 줄."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    for line in reversed(lines):
        if line.startswith("[오류]"):
            return line.removeprefix("[오류]").strip()
    return lines[-1][:300] if lines else ""
