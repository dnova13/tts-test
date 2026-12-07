"""학습 환경 확인: 운영체제, Python, PyTorch, GPU(cuda / mps), ffmpeg, git, 받아 둔 엔진.

사용: python check_env.py
PyTorch가 없어도 실행된다 (없다고 알려 줌).
"""

from __future__ import annotations

import platform
import sys

from common import ENGINES, find_exe, load_config, rel


def pick_device(torch) -> str:
    """NVIDIA면 cuda, 맥이면 mps, 둘 다 없으면 cpu."""
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def check_torch() -> None:
    try:
        import torch
    except ImportError:
        print("PyTorch  : 없음 (tts-train/README.md의 설치 안내 참고)")
        return

    print(f"PyTorch  : {torch.__version__} (CUDA 빌드: {torch.version.cuda or '없음'})")
    device = pick_device(torch)
    print(f"학습 장치: {device}")

    if device == "cuda":
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i)
            major, minor = torch.cuda.get_device_capability(i)
            mem = torch.cuda.get_device_properties(i).total_memory / 1024**3
            print(f"  GPU {i}  : {name}, 메모리 {mem:.1f}GB, 계산 능력 {major}.{minor}")
            cuda_ver = tuple(int(v) for v in (torch.version.cuda or "0.0").split(".")[:2])
            if major >= 12 and cuda_ver < (12, 8):
                print("  ! RTX 50번대는 CUDA 12.8 이상용 PyTorch가 필요합니다")
            if mem < 8:
                print("  ! GPU 메모리가 8GB보다 작습니다. 학습 때 batch를 줄이세요")
    elif device == "mps":
        print("  ! 맥 GPU는 GPT-SoVITS 학습 품질이 낮다고 합니다. 학습은 윈도우에서 합니다")

    # 실제로 그 장치에서 계산이 되는지 확인
    try:
        x = torch.randn(512, 512, device=device)
        float((x @ x).sum())
        print("  계산 시험: 성공")
    except Exception as e:  # noqa: BLE001 - 어떤 오류든 그대로 보여 준다
        print(f"  계산 시험: 실패 ({e})")


def main() -> None:
    print(f"운영체제 : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python   : {sys.version.split()[0]}")
    if not (3, 10) <= sys.version_info[:2] <= (3, 12):
        print("  ! 학습 엔진은 Python 3.10~3.12를 권장합니다")

    for exe in ("git", "ffmpeg"):
        print(f"{exe:<9}: {find_exe(exe) or '없음'}")

    cfg = load_config()
    base = rel(cfg["engines"]["dir"])
    for engine in ENGINES:
        folder = base / cfg["engines"][engine]["folder"]
        print(f"{engine:<9}: {'받아 둠 ' + str(folder) if folder.exists() else '아직 안 받음 (setup_engines.py)'}")

    check_torch()


if __name__ == "__main__":
    main()
