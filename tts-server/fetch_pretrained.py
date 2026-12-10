"""서버에 GPT-SoVITS 사전 학습 모델을 받아 둔다 (도커 이미지에 넣지 않고 compose가 붙여 씀).

사용 (서버에서, 표준 라이브러리만 씀):
  python3 fetch_pretrained.py                     # /srv/tts/models 에 받음
  python3 fetch_pretrained.py --dest ~/tts-models

받는 것 (공식 install.sh와 같은 곳):
  pretrained_models/  약 4.6GB
  G2PWModel/          약 0.6GB
이미 있으면 건너뛴다.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/"
ITEMS = {"pretrained_models": "pretrained_models.zip", "G2PWModel": "G2PWModel.zip"}
CHUNK = 1024 * 1024


def download(url: str, dst: Path) -> None:
    part = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(CHUNK):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="", flush=True)
    print()
    part.replace(dst)


def safe_extract(zip_path: Path, dest: Path) -> None:
    root = dest.resolve()
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            target = (root / m.filename).resolve()
            if not target.is_relative_to(root):
                sys.exit(f"[오류] zip 안에 폴더 밖 경로가 있습니다: {m.filename}")
        z.extractall(root)


def main() -> None:
    ap = argparse.ArgumentParser(description="GPT-SoVITS 사전 학습 모델 받기")
    ap.add_argument("--dest", default="/srv/tts/models", help="받을 폴더 (기본 /srv/tts/models)")
    a = ap.parse_args()
    dest = Path(a.dest).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)

    for folder, zip_name in ITEMS.items():
        if (dest / folder).is_dir() and any((dest / folder).iterdir()):
            print(f"있음: {dest / folder}")
            continue
        zip_path = dest / zip_name
        print(f"받는 중: {zip_name}")
        download(BASE + zip_name, zip_path)
        print(f"푸는 중: {zip_name}")
        safe_extract(zip_path, dest)
        zip_path.unlink()
        if not (dest / folder).is_dir():
            sys.exit(f"[오류] 풀었는데 {folder} 폴더가 없습니다. {dest} 안을 확인하세요")
    free = shutil.disk_usage(dest).free / 1e9
    print(f"완료: {dest} (남은 디스크 {free:.0f}GB)")


if __name__ == "__main__":
    main()
