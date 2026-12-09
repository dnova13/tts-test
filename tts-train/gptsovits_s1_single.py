"""GPT-SoVITS GPT 학습(s1_train.py)을 GPU 1개로 돌리는 실행기. train_gptsovits.py가 윈도우에서 쓴다.

왜 필요한가 (2026-12-09, 윈도우 + torch 2.11):
  s1_train.py는 GPU가 있으면 GPU 개수와 상관없이 DDP를 쓰고, 윈도우에서는 gloo를 쓴다.
  gloo가 GPU 텐서를 all_reduce하다가 access violation(0xC0000005)으로 죽는다.

하는 일 (엔진 코드는 고치지 않는다):
  1. GPU가 1개 이하면 DDPStrategy 대신 "auto"(단일 장치)를 쓰게 한다.
  2. 데이터 순서를 정하는 bucket_sampler가 dist.get_rank()를 부르므로
     혼자 쓰는 1-프로세스 gloo 그룹을 미리 만들어 둔다 (여기서는 GPU 텐서가 오가지 않는다).
  3. s1_train.py를 그대로 실행한다.

사용 (GPT-SoVITS 저장소 루트에서, s1_train.py와 같은 인자):
  python gptsovits_s1_single.py --config_file TEMP/tmp_s1.yaml
"""

from __future__ import annotations

import runpy
import socket
import sys
from pathlib import Path

S1_TRAIN = Path("GPT_SoVITS") / "s1_train.py"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> None:
    if not S1_TRAIN.exists():
        sys.exit(f"GPT-SoVITS 저장소 루트에서 실행해야 합니다: {S1_TRAIN}이 없습니다")

    import pytorch_lightning.strategies as pl_strategies
    import torch
    import torch.distributed as dist

    if torch.cuda.device_count() <= 1:
        # s1_train.py가 import할 때 이 값을 가져가므로, 실행 전에 바꿔 둔다
        pl_strategies.DDPStrategy = lambda *args, **kwargs: "auto"
        dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{free_port()}", rank=0, world_size=1)
        print("GPT 학습: GPU 1개 → DDP 대신 단일 장치로 실행")

    sys.argv = [str(S1_TRAIN), *sys.argv[1:]]
    runpy.run_path(str(S1_TRAIN), run_name="__main__")


if __name__ == "__main__":
    main()
