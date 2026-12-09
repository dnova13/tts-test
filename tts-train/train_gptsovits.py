"""GPT-SoVITS 파인튜닝을 명령 하나로 돌린다 (WebUI의 학습 단계와 같은 순서).

  1A 글 → 발음·BERT 특징     prepare_datasets/1-get-text.py
  1B 소리 → HuBERT 특징       prepare_datasets/2-get-hubert-wav32k.py (+ Pro는 2-get-sv.py)
  1C 소리 토큰                prepare_datasets/3-get-semantic.py
  2  SoVITS 학습              s2_train.py
  3  GPT 학습                 s1_train.py
  4  내보내기                 tts-speak/models/<이름>/ 에 가중치 + 참고 음성 + model.json

먼저 prepare_data.py --voice <이름> --engine gptsovits 로 학습 목록을 만든다.

사용 (GPT-SoVITS 패키지가 설치된 Python으로 실행하거나 --python으로 지정):
  python train_gptsovits.py --voice nishow
  python train_gptsovits.py --voice nishow --sovits-epochs 8 --gpt-epochs 15 --version v2
  python train_gptsovits.py --voice nishow --only export     # 내보내기만 다시

GPU: NVIDIA가 있으면 GPT-SoVITS가 알아서 cuda를 쓴다. 맥은 CPU로 학습한다 (공식: 맥 GPU 학습 품질 낮음).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from common import ROOT, fail, load_config, rel

# 저장소 루트 기준 경로 (GPT-SoVITS config.py / webui.py와 같은 값)
BERT = "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large"
HUBERT = "GPT_SoVITS/pretrained_models/chinese-hubert-base"
SV = "GPT_SoVITS/pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt"
PRETRAINED = {
    "v2": ("GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth",
           "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"),
    "v2Pro": ("GPT_SoVITS/pretrained_models/v2Pro/s2Gv2Pro.pth", "GPT_SoVITS/pretrained_models/s1v3.ckpt"),
    "v2ProPlus": ("GPT_SoVITS/pretrained_models/v2Pro/s2Gv2ProPlus.pth", "GPT_SoVITS/pretrained_models/s1v3.ckpt"),
}
STEPS = ("prepare", "sovits", "gpt", "export")
SPEAK_MODELS = ROOT.parent / "tts-speak" / "models"
S1_SINGLE = Path(__file__).resolve().parent / "gptsovits_s1_single.py"  # 윈도우 GPT 학습 실행기


def cuda_available(python: str) -> bool:
    code = "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"
    return subprocess.run([python, "-c", code], capture_output=True).returncode == 0


def run(python: str, script: str, repo: Path, env: dict[str, str], args: list[str] | None = None) -> None:
    """GPT-SoVITS 스크립트를 저장소 루트에서 실행한다. 실패하면 멈춘다."""
    print(f"\n▶ {script} {' '.join(args or [])}")
    full_env = {**os.environ, **env, "PYTHONPATH": os.pathsep.join([str(repo), str(repo / "GPT_SoVITS")])}
    result = subprocess.run([python, "-s", script, *(args or [])], cwd=repo, env=full_env)
    if result.returncode != 0:
        fail(f"{script} 실패 (종료 코드 {result.returncode})")


def merge_parts(opt_dir: Path, pattern: str, merged: str, header: str | None = None) -> None:
    """1A·1C는 part별 파일을 만든다. WebUI처럼 하나로 합친다."""
    lines: list[str] = [header] if header else []
    parts = sorted(opt_dir.glob(pattern))
    if not parts:
        fail(f"{opt_dir}에 {pattern} 결과가 없습니다")
    for p in parts:
        lines += [l for l in p.read_text(encoding="utf-8").strip("\n").split("\n") if l]
        p.unlink()  # 합친 뒤에는 필요 없는 중간 파일 (WebUI와 같음)
    (opt_dir / merged).write_text("\n".join(lines) + "\n", encoding="utf-8")


def step_prepare(a, repo: Path, opt_dir: Path, list_path: Path, wav_dir: Path, is_half: bool) -> None:
    common = {"inp_text": str(list_path), "inp_wav_dir": str(wav_dir), "exp_name": a.voice,
              "opt_dir": str(opt_dir), "i_part": "0", "all_parts": "1", "_CUDA_VISIBLE_DEVICES": "0",
              "is_half": str(is_half), "version": a.version}
    opt_dir.mkdir(parents=True, exist_ok=True)

    run(a.python, "GPT_SoVITS/prepare_datasets/1-get-text.py", repo, {**common, "bert_pretrained_dir": BERT})
    merge_parts(opt_dir, "2-name2text-*.txt", "2-name2text.txt")

    hubert_env = {**common, "cnhubert_base_dir": HUBERT, "sv_path": SV}
    run(a.python, "GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py", repo, hubert_env)
    if "Pro" in a.version:
        run(a.python, "GPT_SoVITS/prepare_datasets/2-get-sv.py", repo, hubert_env)

    s2g, _ = PRETRAINED[a.version]
    run(a.python, "GPT_SoVITS/prepare_datasets/3-get-semantic.py", repo,
        {**common, "pretrained_s2G": s2g, "s2config_path": s2_config_file(a.version)})
    merge_parts(opt_dir, "6-name2semantic-*.tsv", "6-name2semantic.tsv", header="item_name\tsemantic_audio")


def s2_config_file(version: str) -> str:
    return f"GPT_SoVITS/configs/s2{version}.json" if "Pro" in version else "GPT_SoVITS/configs/s2.json"


def step_sovits(a, repo: Path, opt_dir: Path, is_half: bool, tmp: Path) -> None:
    data = json.loads((repo / s2_config_file(a.version)).read_text(encoding="utf-8"))
    batch = a.batch if is_half else max(1, a.batch // 2)
    s2g, _ = PRETRAINED[a.version]
    data["train"].update({
        "fp16_run": is_half, "batch_size": batch, "epochs": a.sovits_epochs, "text_low_lr_rate": 0.4,
        "pretrained_s2G": s2g, "pretrained_s2D": s2g.replace("s2G", "s2D"),
        "if_save_latest": True, "if_save_every_weights": True, "save_every_epoch": a.sovits_epochs,
        "gpu_numbers": "0", "grad_ckpt": False, "lora_rank": 32,
    })
    data["model"]["version"] = a.version
    data["data"]["exp_dir"] = data["s2_ckpt_dir"] = str(opt_dir)
    data["save_weight_dir"] = f"SoVITS_weights_{a.version}"
    data["name"] = a.voice
    data["version"] = a.version
    (opt_dir / f"logs_s2_{a.version}").mkdir(parents=True, exist_ok=True)
    cfg_path = tmp / "tmp_s2.json"
    cfg_path.write_text(json.dumps(data), encoding="utf-8")
    run(a.python, "GPT_SoVITS/s2_train.py", repo, {"version": a.version}, ["--config", str(cfg_path)])


def step_gpt(a, repo: Path, opt_dir: Path, is_half: bool, tmp: Path) -> None:
    import yaml  # GPT-SoVITS 환경에 있음 (PyYAML)

    data = yaml.safe_load((repo / "GPT_SoVITS/configs/s1longer-v2.yaml").read_text(encoding="utf-8"))
    batch = a.batch if is_half else max(1, a.batch // 2)
    _, s1 = PRETRAINED[a.version]
    if not is_half:
        data["train"]["precision"] = "32"
    data["train"].update({
        "batch_size": batch, "epochs": a.gpt_epochs, "save_every_n_epoch": a.gpt_epochs,
        "if_save_every_weights": True, "if_save_latest": True, "if_dpo": False,
        "half_weights_save_dir": f"GPT_weights_{a.version}", "exp_name": a.voice,
    })
    data["pretrained_s1"] = s1
    data["train_semantic_path"] = str(opt_dir / "6-name2semantic.tsv")
    data["train_phoneme_path"] = str(opt_dir / "2-name2text.txt")
    data["output_dir"] = str(opt_dir / f"logs_s1_{a.version}")
    cfg_path = tmp / "tmp_s1.yaml"
    cfg_path.write_text(yaml.dump(data, default_flow_style=False), encoding="utf-8")
    # 윈도우: s1_train.py가 GPU 1개에도 DDP(gloo)를 써서 죽는다 → 단일 GPU 실행기로 감싼다
    script = str(S1_SINGLE) if sys.platform == "win32" else "GPT_SoVITS/s1_train.py"
    run(a.python, script, repo,
        {"version": a.version, "hz": "25hz", "_CUDA_VISIBLE_DEVICES": "0"}, ["--config_file", str(cfg_path)])


def latest(folder: Path, prefix: str, suffix: str) -> Path:
    files = [p for p in folder.glob(f"{prefix}*{suffix}") if p.is_file()]
    if not files:
        fail(f"학습 결과가 없습니다: {folder}/{prefix}*{suffix}")
    return max(files, key=lambda p: p.stat().st_mtime)


def step_export(a, repo: Path, list_path: Path) -> None:
    sovits = latest(repo / f"SoVITS_weights_{a.version}", f"{a.voice}_", ".pth")
    gpt = latest(repo / f"GPT_weights_{a.version}", f"{a.voice}-", ".ckpt")

    # 참고 음성: 지정한 것, 없으면 학습 목록의 첫 녹음
    first = list_path.read_text(encoding="utf-8").splitlines()[0].split("|")
    ref_audio = Path(a.ref_audio) if a.ref_audio else Path(first[0])
    ref_text = a.ref_text or first[3]

    dst = SPEAK_MODELS / a.export_name
    if (dst / "model.json").exists():
        fail(f"이미 있는 모델 폴더입니다: {dst} (덮어쓰지 않습니다. --export-name으로 다른 이름을 주세요)")
    dst.mkdir(parents=True, exist_ok=True)
    for src in (sovits, gpt):
        shutil.copy2(src, dst / src.name)
    shutil.copy2(ref_audio, dst / "ref.wav")
    spec = {
        "engine": "gptsovits",
        "engine_repo": Path(os.path.relpath(repo, dst)).as_posix(),
        "language": "ko",
        "gpt": gpt.name,
        "sovits": sovits.name,
        "ref_audio": "ref.wav",
        "ref_text": ref_text,
        "device": "cpu",
    }
    (dst / "model.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n내보내기 완료: {dst}\n  GPT    {gpt.name}\n  SoVITS {sovits.name}")
    print(f"실행: cd tts-speak && python speak.py {a.export_name}")


def main() -> None:
    ap = argparse.ArgumentParser(description="GPT-SoVITS 파인튜닝")
    ap.add_argument("--voice", required=True, help="prepare_data.py --voice 와 같은 이름")
    ap.add_argument("--version", default="v2", choices=list(PRETRAINED), help="기본 모델 버전 (기본 v2)")
    ap.add_argument("--sovits-epochs", type=int, default=8)
    ap.add_argument("--gpt-epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=4, help="GPU 메모리가 작으면 줄인다 (CPU는 절반으로 줄여 씀)")
    ap.add_argument("--python", default=sys.executable, help="GPT-SoVITS 패키지가 설치된 Python")
    ap.add_argument("--only", choices=STEPS, help="이 단계만 실행")
    ap.add_argument("--export-name", help="tts-speak/models/ 아래 폴더 이름 (기본: <voice>_trained)")
    ap.add_argument("--ref-audio", help="실행 때 쓸 참고 음성 (기본: 학습 목록의 첫 녹음)")
    ap.add_argument("--ref-text", help="참고 음성의 문장 (기본: 학습 목록의 첫 문장)")
    a = ap.parse_args()
    a.export_name = a.export_name or f"{a.voice}_trained"

    cfg = load_config()
    repo = rel(cfg["engines"]["dir"]) / cfg["engines"]["gptsovits"]["folder"]
    if not (repo / "GPT_SoVITS").is_dir():
        fail(f"GPT-SoVITS가 없습니다: {repo} (setup_engines.py)")
    data_dir = rel(cfg["output"]["dir"]) / "gptsovits" / a.voice
    list_path = data_dir / "train.list"
    if not list_path.exists():
        fail(f"학습 목록이 없습니다: {list_path} (prepare_data.py --voice {a.voice} --engine gptsovits)")
    opt_dir = repo / "logs" / a.voice  # WebUI와 같은 위치 (exp_root=logs)
    tmp = repo / "TEMP"
    tmp.mkdir(exist_ok=True)
    # 가중치 저장 폴더 (WebUI는 시작할 때 만든다. 없으면 학습 끝에 저장이 실패함)
    for folder in (f"SoVITS_weights_{a.version}", f"GPT_weights_{a.version}"):
        (repo / folder).mkdir(exist_ok=True)

    is_half = cuda_available(a.python)
    print(f"GPT-SoVITS {a.version}, 장치 {'cuda (반정밀도)' if is_half else 'cpu'}, 목소리 {a.voice}")

    steps = [a.only] if a.only else list(STEPS)
    if "prepare" in steps:
        step_prepare(a, repo, opt_dir, list_path, data_dir / "wavs", is_half)
    if "sovits" in steps:
        step_sovits(a, repo, opt_dir, is_half, tmp)
    if "gpt" in steps:
        step_gpt(a, repo, opt_dir, is_half, tmp)
    if "export" in steps:
        step_export(a, repo, list_path)


if __name__ == "__main__":
    main()
