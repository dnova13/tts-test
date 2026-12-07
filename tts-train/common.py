"""학습 도구 공통 코드: 설정 읽기, 경로 처리, 외부 명령 찾기.

맥·윈도우 둘 다 되게 pathlib과 표준 라이브러리만 쓴다.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

try:
    import tomllib  # Python 3.11+
except ImportError:  # Python 3.10 (GPT-SoVITS 공식 예시 환경)
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ImportError:
        print("[오류] Python 3.10에서는 tomli가 필요합니다: pip install tomli", file=sys.stderr)
        sys.exit(1)

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.toml"
ENGINES = ("gptsovits", "melo")


def load_config() -> dict:
    with CONFIG_PATH.open("rb") as f:
        return tomllib.load(f)


def rel(path: str) -> Path:
    """설정 파일 기준 상대 경로를 절대 경로로 바꾼다."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def find_exe(name: str) -> str | None:
    """PATH 또는 학습 도구 폴더에서 실행 파일을 찾는다 (윈도우는 .exe)."""
    found = shutil.which(name)
    if found:
        return found
    for candidate in (ROOT / name, ROOT / f"{name}.exe"):
        if candidate.exists():
            return str(candidate)
    return None


def fail(msg: str) -> None:
    print(f"[오류] {msg}", file=sys.stderr)
    sys.exit(1)
