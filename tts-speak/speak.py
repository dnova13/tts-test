"""키보드로 친 글을 목소리로 읽는 실행 앱.

사용:
  python speak.py                 # models/system (컴퓨터 내장 목소리)
  python speak.py myvoice         # models/myvoice
  python speak.py --list          # 쓸 수 있는 모델 목록
  python speak.py myvoice --save out   # 만든 소리를 out/ 에 wav로도 저장
  python speak.py myvoice --lang ja    # 읽을 글의 언어 (기본: 모델 언어. GPT-SoVITS만)

입력 중 명령:
  /q          끝내기
  Ctrl+C      읽는 중이면 멈춤, 아니면 끝내기
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import audio as audio_io  # noqa: E402
from engines import Audio, load_engine, read_spec  # noqa: E402

MODELS = ROOT / "models"


def model_names() -> list[tuple[str, str]]:
    """(폴더 이름, 엔진 이름) 목록. model.json을 못 읽으면 엔진 자리에 오류를 넣는다."""
    result = []
    for d in sorted(p for p in MODELS.iterdir() if p.is_dir()):
        try:
            result.append((d.name, read_spec(d)["engine"]))
        except (OSError, ValueError) as e:
            result.append((d.name, f"읽기 실패: {e}"))
    return result


def list_models() -> None:
    for name, engine in model_names():
        print(f"  {name:<16} {engine}")


def play(audio: Audio) -> None:
    try:
        audio_io.play(audio)
    except KeyboardInterrupt:
        audio_io.stop()
        print("  ■ 멈춤")


def main() -> None:
    ap = argparse.ArgumentParser(description="키보드 → 목소리")
    ap.add_argument("model", nargs="?", default="system", help="models/ 안의 폴더 이름 (기본: system)")
    ap.add_argument("--list", action="store_true", help="모델 목록")
    ap.add_argument("--save", metavar="DIR", help="만든 소리를 이 폴더에 wav로도 저장")
    ap.add_argument("--lang", choices=["ko", "ja", "en"], help="읽을 글의 언어 (기본: 모델 언어. GPT-SoVITS만)")
    args = ap.parse_args()

    if args.list:
        list_models()
        return

    # GPT-SoVITS 엔진은 불러올 때 작업 폴더를 바꾸므로 저장 위치를 먼저 절대 경로로 정한다
    save_dir = Path(args.save).resolve() if args.save else None
    model_dir = MODELS / args.model
    print(f"모델 불러오는 중: {model_dir.name}")
    started = time.perf_counter()
    try:
        engine = load_engine(model_dir)
    except Exception as e:  # noqa: BLE001 - 불러오기 실패 이유를 그대로 보여 준다
        print(f"[오류] {e}", file=sys.stderr)
        sys.exit(1)
    print(f"준비 완료 ({time.perf_counter() - started:.1f}초). 글을 입력하고 Enter. 끝내기: /q")

    count = 0
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text == "/q":
            break

        started = time.perf_counter()
        try:
            audio = engine.speak(text, args.lang)
        except KeyboardInterrupt:
            engine.stop()
            print("  ■ 멈춤")
            continue
        except Exception as e:  # noqa: BLE001 - 한 문장이 실패해도 앱은 계속
            print(f"  [오류] {e}")
            continue
        took = time.perf_counter() - started

        if audio is None:  # 엔진이 직접 읽음
            print(f"  ✓ 읽기 끝 ({took:.2f}초)")
            continue

        count += 1
        print(f"  ▶ 재생 중... ({took:.2f}초 만에 생성, 소리 {audio.seconds:.1f}초, RTF {took / max(audio.seconds, 1e-6):.2f})")
        if save_dir:
            print(f"  저장: {audio_io.save_wav(audio, save_dir, count)}")
        try:
            play(audio)
        except RuntimeError as e:
            print(f"  [오류] {e}")


if __name__ == "__main__":
    main()
