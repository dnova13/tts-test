"""학습 서버에서 완성된 모델을 받아 models/<이름>/ 에 푼다 (또는 받아 둔 zip을 푼다).

사용:
  python fetch_model.py --server https://tts.example.com --list            # 서버의 작업 목록
  python fetch_model.py --server https://tts.example.com --job <작업ID> --name myvoice
  python fetch_model.py --zip myvoice.zip --name myvoice                    # 웹 화면에서 받은 zip

서버 자체에는 인증이 없다. VPN(Tailscale) 또는 Cloudflare Access로 막는다.
Cloudflare Access로 막은 서버면 서비스 토큰을 환경 변수로 준다 (깃·명령 기록에 남지 않게):
  CF_ACCESS_CLIENT_ID
  CF_ACCESS_CLIENT_SECRET

받은 모델에는 엔진 경로가 없다. GPT-SoVITS는 tts-train/engines/GPT-SoVITS (또는 TTS_GPTSOVITS_REPO)를 쓴다.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
SAFE = re.compile(r"^[\w\-. ()]+$")
MAX_UNZIPPED = 4 * 1024 ** 3


def fail(msg: str) -> None:
    sys.exit(f"[오류] {msg}")


def headers() -> dict[str, str]:
    h = {"User-Agent": "tts-speak"}
    if cid := os.environ.get("CF_ACCESS_CLIENT_ID"):
        h["CF-Access-Client-Id"] = cid
        h["CF-Access-Client-Secret"] = os.environ.get("CF_ACCESS_CLIENT_SECRET", "")
    return h


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers=headers())
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read()).get("detail", e.reason)
        except Exception:  # noqa: BLE001
            detail = e.reason
        fail(f"서버 응답 {e.code}: {detail}")
    except urllib.error.URLError as e:
        fail(f"서버에 연결하지 못했습니다: {e.reason}")
    raise AssertionError


def list_jobs(server: str) -> None:
    jobs = json.loads(get(f"{server}/jobs"))
    if not jobs:
        print("작업이 없습니다")
    for j in jobs:
        made = time.strftime("%m-%d %H:%M", time.localtime(j["created"]))
        print(f"{j['id']}  {j['status_ko']:<5} {made}  {j['name']}  ({j['clips']}개 {j['seconds']}초)")


def install(data: bytes, name: str) -> None:
    if not SAFE.match(name) or name in (".", ".."):
        fail(f"쓸 수 없는 이름입니다: {name}")
    dst = MODELS / name
    if dst.exists():
        fail(f"이미 있는 모델입니다: {dst} (다른 --name을 주세요)")
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        fail("zip 파일이 아닙니다")
    names = [i.filename for i in z.infolist() if not i.is_dir()]
    if "model.json" not in names:
        fail("model.json이 없는 zip입니다")
    if sum(i.file_size for i in z.infolist()) > MAX_UNZIPPED:
        fail("zip이 너무 큽니다")
    for n in names:  # 모델 zip은 폴더 없이 파일만 든다. 경로가 있으면 거절
        if "/" in n or "\\" in n or not SAFE.match(n):
            fail(f"zip 안에 허용하지 않는 이름이 있습니다: {n}")
    spec = json.loads(z.read("model.json"))
    dst.mkdir(parents=True)
    for n in names:
        (dst / n).write_bytes(z.read(n))
    print(f"모델 설치: {dst} (엔진 {spec.get('engine')}, 파일 {len(names)}개)")
    print(f"실행: python gui.py {name}   또는   python speak.py {name}")


def main() -> None:
    ap = argparse.ArgumentParser(description="학습 서버의 모델 받기")
    ap.add_argument("--server", help="서버 주소 (예: https://tts.example.com)")
    ap.add_argument("--list", action="store_true", help="서버의 작업 목록")
    ap.add_argument("--job", help="받을 작업 ID")
    ap.add_argument("--zip", help="이미 받아 둔 모델 zip")
    ap.add_argument("--name", help="models/ 아래 폴더 이름")
    a = ap.parse_args()

    if a.zip:
        if not a.name:
            fail("--name을 주세요")
        install(Path(a.zip).read_bytes(), a.name)
        return
    if not a.server:
        fail("--server 또는 --zip을 주세요")
    server = a.server.rstrip("/")
    if a.list or not a.job:
        list_jobs(server)
        return
    if not a.name:
        fail("--name을 주세요")
    install(get(f"{server}/jobs/{a.job}/model"), a.name)


if __name__ == "__main__":
    main()
