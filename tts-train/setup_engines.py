"""학습 코드(GPT-SoVITS, MeloTTS)를 engines/ 폴더로 받는다.

사용:
  python setup_engines.py                 # 둘 다
  python setup_engines.py --engine melo   # 하나만

이미 받아 둔 폴더가 있으면 건너뛴다 (지우거나 덮어쓰지 않음).
받은 뒤 각 엔진의 설치는 tts-train/README.md의 안내를 따른다.
"""

from __future__ import annotations

import argparse
import subprocess

from common import ENGINES, fail, find_exe, load_config, rel


def main() -> None:
    ap = argparse.ArgumentParser(description="학습 코드 받기")
    ap.add_argument("--engine", choices=ENGINES, help="한 엔진만 (기본: 둘 다)")
    args = ap.parse_args()

    git = find_exe("git")
    if not git:
        fail("git이 없습니다")
    cfg = load_config()
    base = rel(cfg["engines"]["dir"])
    base.mkdir(parents=True, exist_ok=True)

    for engine in [args.engine] if args.engine else ENGINES:
        ecfg = cfg["engines"][engine]
        dst = base / ecfg["folder"]
        if dst.exists():
            print(f"[{engine}] 이미 있음: {dst}")
            continue
        print(f"[{engine}] 받는 중: {ecfg['repo']}")
        if subprocess.run([git, "clone", "--depth", "1", ecfg["repo"], str(dst)]).returncode != 0:
            fail(f"[{engine}] 받기 실패")
        print(f"[{engine}] 완료: {dst}")


if __name__ == "__main__":
    main()
