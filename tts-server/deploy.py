"""서버에서 학습 서버를 (다시) 올린다: 코드 받기 → 확인 → 이미지 빌드 → 컨테이너 시작 → 동작 확인.

사용 (서버의 저장소 안에서, 표준 라이브러리만 씀):
  python3 tts-server/deploy.py --nginx          # nginx 입구까지 (시험 단계)
  python3 tts-server/deploy.py                  # api, worker만 (VPN/Access로 바꾼 뒤)
  python3 tts-server/deploy.py --cpu --no-pull  # GPU 없는 곳(맥)에서 구조만 시험
  python3 tts-server/deploy.py --down           # 내리기
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULTS = {
    "TTS_DATA_DIR": "/srv/tts/data",
    "TTS_PRETRAINED_DIR": "/srv/tts/models/pretrained_models",
    "TTS_G2PW_DIR": "/srv/tts/models/G2PWModel",
    "TTS_API_PORT": "8000",
}


def fail(msg: str) -> None:
    sys.exit(f"[오류] {msg}")


def run(cmd: list[str], **kw) -> None:
    print("$", " ".join(cmd), flush=True)
    if subprocess.run(cmd, **kw).returncode != 0:
        fail(f"명령 실패: {' '.join(cmd)}")


def settings() -> dict[str, str]:
    """compose와 같은 순서: 기본값 < tts-server/.env < 환경 변수."""
    s = dict(DEFAULTS)
    env_file = HERE / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                s[k.strip()] = v.strip()
    s.update({k: v for k, v in os.environ.items() if k in s})
    return s


def compose_cmd(a) -> list[str]:
    cmd = ["docker", "compose", "-f", str(HERE / "compose.yaml")]
    if a.cpu:
        cmd += ["-f", str(HERE / "compose.cpu.yaml")]
    if a.nginx or a.down:
        cmd += ["--profile", "nginx"]
    return cmd


def check(a, s: dict[str, str]) -> None:
    if a.nginx and not (HERE / "nginx" / "allow.conf").is_file():
        fail("tts-server/nginx/allow.conf 가 없습니다. allow.conf.example 을 복사해서 내 IP를 적으세요 "
             "(서버에 인증이 없어서 IP 제한 없이 열지 않습니다)")
    data = Path(s["TTS_DATA_DIR"])
    if not data.is_dir():
        fail(f"데이터 폴더가 없습니다: {data} (만들고 컨테이너 UID에게 쓰기 권한을 주세요)")
    if not os.access(data, os.W_OK):
        print(f"[주의] 지금 계정은 {data} 에 쓸 수 없습니다. 컨테이너 UID(TTS_UID)가 쓸 수 있는지 확인하세요")
    for key in ("TTS_PRETRAINED_DIR", "TTS_G2PW_DIR"):
        p = Path(s[key])
        if not p.is_dir() or not any(p.iterdir()):
            fail(f"사전 학습 모델이 없습니다: {p} (python3 tts-server/fetch_pretrained.py)")


def wait_health(port: str, seconds: int = 60) -> None:
    url = f"http://127.0.0.1:{port}/health"
    end = time.time() + seconds
    while time.time() < end:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    print(f"api 응답 확인: {url}")
                    return
        except OSError:
            pass
        time.sleep(2)
    fail(f"api가 응답하지 않습니다: {url} (docker compose logs api)")


def main() -> None:
    ap = argparse.ArgumentParser(description="학습 서버 배포")
    ap.add_argument("--nginx", action="store_true", help="nginx 입구도 띄운다 (allow.conf 필요)")
    ap.add_argument("--cpu", action="store_true", help="GPU 없이 (compose.cpu.yaml)")
    ap.add_argument("--no-pull", action="store_true", help="git pull 하지 않는다")
    ap.add_argument("--down", action="store_true", help="컨테이너를 내린다")
    a = ap.parse_args()

    if a.down:
        run(compose_cmd(a) + ["down"])
        return
    s = settings()
    if not a.no_pull:
        run(["git", "-C", str(ROOT), "pull", "--ff-only"])
    check(a, s)
    run(compose_cmd(a) + ["up", "-d", "--build"], env={**os.environ, **s})
    wait_health(s["TTS_API_PORT"])
    time.sleep(3)
    run(compose_cmd(a) + ["ps"])
    print("워커 기록: docker compose -f tts-server/compose.yaml logs -f worker")


if __name__ == "__main__":
    main()
