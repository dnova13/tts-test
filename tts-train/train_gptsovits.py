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

서버 워커가 부를 때 (작업 폴더 안에서만 읽고 쓴다. 이어서 학습할 일이 없다):
  python train_gptsovits.py --voice voice --prepared <작업>/work/prepared/gptsovits \
      --work <작업>/work/train --out <작업>/work/model --zip <작업>/model.zip --progress json

GPU: NVIDIA가 있으면 GPT-SoVITS가 알아서 cuda를 쓴다. 맥은 CPU로 학습한다 (공식: 맥 GPU 학습 품질 낮음).
"""

from __future__ import annotations

import argparse
import codecs
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

from common import ROOT, fail, load_config, progress, rel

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
MODEL_FORMAT = 1  # model.json 형식 버전 (앱과 서버의 호환 확인용)


@dataclass
class Paths:
    """학습이 읽고 쓰는 곳. 로컬은 엔진 폴더 안(WebUI와 같은 곳), 서버는 작업 폴더 안."""
    opt_dir: Path      # 1A~1C 결과, 학습 중간 기록
    sovits_dir: Path   # SoVITS 가중치
    gpt_dir: Path      # GPT 가중치
    tmp: Path          # 학습 설정 임시 파일


def make_paths(a, repo: Path) -> Paths:
    if a.work:
        work = Path(a.work).resolve()
        p = Paths(work / "logs", work / "weights" / "sovits", work / "weights" / "gpt", work / "tmp")
    else:
        # 가중치 폴더는 WebUI가 시작할 때 만든다. 없으면 학습 끝에 저장이 실패한다
        p = Paths(repo / "logs" / a.voice, repo / f"SoVITS_weights_{a.version}",
                  repo / f"GPT_weights_{a.version}", repo / "TEMP")
    for d in (p.opt_dir, p.sovits_dir, p.gpt_dir, p.tmp):
        d.mkdir(parents=True, exist_ok=True)
    return p


def cuda_available(python: str) -> bool:
    code = "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"
    return subprocess.run([python, "-c", code], capture_output=True).returncode == 0


ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def run(python: str, script: str, repo: Path, env: dict[str, str], args: list[str] | None = None,
        watch=None) -> None:
    """GPT-SoVITS 스크립트를 저장소 루트에서 실행한다. 실패하면 멈춘다.
    출력은 그대로 내보내고, watch가 있으면 줄마다(진행 막대의 \r 갱신 포함) 넘겨 진행률을 읽게 한다."""
    print(f"\n▶ {script} {' '.join(args or [])}", flush=True)
    full_env = {**os.environ, **env, "PYTHONPATH": os.pathsep.join([str(repo), str(repo / "GPT_SoVITS")])}
    proc = subprocess.Popen([python, "-s", script, *(args or [])], cwd=repo, env=full_env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    pending = ""
    assert proc.stdout is not None
    while chunk := proc.stdout.read1(65536):  # type: ignore[attr-defined]
        text = ANSI.sub("", decoder.decode(chunk))
        sys.stdout.write(text)
        sys.stdout.flush()
        if watch:
            parts = re.split(r"[\r\n]", pending + text)
            pending = parts.pop()
            for line in parts:
                watch(line)
    if proc.wait() != 0:
        fail(f"{script} 실패 (종료 코드 {proc.returncode})")


class EpochWatch:
    """학습 출력에서 몇 번째 반복(epoch)의 몇 번째 묶음인지 읽어 @progress로 낸다 (몇 초에 한 번).
    SoVITS(s2_train): tqdm 막대 "12/50 [" + 반복 끝 "====> Epoch: 3"
    GPT(s1_train, Lightning): "Epoch 3/14 ━━━ 20/50" (반복 번호는 0부터)"""
    EVERY_SEC = 3.0

    def __init__(self, show: bool, step: str, label: str, epochs: int) -> None:
        self.show, self.step, self.label, self.epochs = show, step, label, epochs
        self.started = step == "gpt"  # SoVITS는 "start training" 전의 데이터 검사 막대를 무시한다
        self.done, self.last_emit, self.last_epoch = 0, 0.0, -1

    def __call__(self, line: str) -> None:
        if "start training from epoch" in line:
            self.started = True
            return
        if not self.started:
            return
        if m := re.search(r"====> Epoch: (\d+)", line):
            self.done = int(m.group(1))
            self.emit(self.done, 0, 1, force=True)
        elif self.step == "gpt" and (m := re.search(r"Epoch (\d+)/(\d+)\D+?(\d+)/(\d+)", line)):
            self.emit(int(m.group(1)), int(m.group(3)), int(m.group(4)))
        elif self.step == "sovits" and (m := re.search(r"(\d+)/(\d+) \[", line)):
            self.emit(self.done, int(m.group(1)), int(m.group(2)))

    def emit(self, epochs_done: int, i: int, n: int, force: bool = False) -> None:
        frac = min(1.0, (epochs_done + (i / n if n else 0)) / max(1, self.epochs))
        epoch = min(self.epochs, epochs_done + (0 if force else 1))
        now = time.time()
        if not force and epoch == self.last_epoch and now - self.last_emit < self.EVERY_SEC:
            return
        self.last_emit, self.last_epoch = now, epoch
        # 진행 막대(tqdm)는 줄바꿈 없이 \r로만 갱신한다. 워커는 '@progress'로 시작하는 줄만 읽으므로 줄을 바꾼다
        if self.show:
            sys.stdout.write("\n")
        progress(self.show, self.step, label=self.label, epochs=self.epochs, epoch=epoch, frac=round(frac, 3))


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
    show = a.progress == "json"
    common = {"inp_text": str(list_path), "inp_wav_dir": str(wav_dir), "exp_name": a.voice,
              "opt_dir": str(opt_dir), "i_part": "0", "all_parts": "1", "_CUDA_VISIBLE_DEVICES": "0",
              "is_half": str(is_half), "version": a.version}
    opt_dir.mkdir(parents=True, exist_ok=True)

    progress(show, "1A", label="글 특징")
    run(a.python, "GPT_SoVITS/prepare_datasets/1-get-text.py", repo, {**common, "bert_pretrained_dir": BERT})
    merge_parts(opt_dir, "2-name2text-*.txt", "2-name2text.txt")

    progress(show, "1B", label="소리 특징")
    hubert_env = {**common, "cnhubert_base_dir": HUBERT, "sv_path": SV}
    run(a.python, "GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py", repo, hubert_env)
    # 이 스크립트는 녹음 하나가 실패해도 오류를 찍고 정상 종료한다. 결과가 없으면 여기서 멈춘다
    # (그냥 두면 뒤의 SoVITS 학습에서 ZeroDivisionError로 엉뚱하게 실패함)
    if not any((opt_dir / "4-cnhubert").glob("*.pt")):
        fail(f"소리 특징을 하나도 만들지 못했습니다 ({opt_dir / '4-cnhubert'}). 위 기록의 Traceback을 확인하세요 "
             "(엔진 폴더에 쓰기 권한이 없으면 생김)")
    if "Pro" in a.version:
        run(a.python, "GPT_SoVITS/prepare_datasets/2-get-sv.py", repo, hubert_env)

    s2g, _ = PRETRAINED[a.version]
    progress(show, "1C", label="소리 토큰")
    run(a.python, "GPT_SoVITS/prepare_datasets/3-get-semantic.py", repo,
        {**common, "pretrained_s2G": s2g, "s2config_path": s2_config_file(a.version)})
    merge_parts(opt_dir, "6-name2semantic-*.tsv", "6-name2semantic.tsv", header="item_name\tsemantic_audio")


def s2_config_file(version: str) -> str:
    return f"GPT_SoVITS/configs/s2{version}.json" if "Pro" in version else "GPT_SoVITS/configs/s2.json"


def step_sovits(a, repo: Path, opt_dir: Path, is_half: bool, tmp: Path, sovits_dir: Path) -> None:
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
    data["save_weight_dir"] = str(sovits_dir)
    data["name"] = a.voice
    data["version"] = a.version
    (opt_dir / f"logs_s2_{a.version}").mkdir(parents=True, exist_ok=True)
    cfg_path = tmp / "tmp_s2.json"
    cfg_path.write_text(json.dumps(data), encoding="utf-8")
    run(a.python, "GPT_SoVITS/s2_train.py", repo, {"version": a.version}, ["--config", str(cfg_path)],
        watch=EpochWatch(a.progress == "json", "sovits", "SoVITS 학습", a.sovits_epochs))


def step_gpt(a, repo: Path, opt_dir: Path, is_half: bool, tmp: Path, gpt_dir: Path) -> None:
    import yaml  # GPT-SoVITS 환경에 있음 (PyYAML)

    data = yaml.safe_load((repo / "GPT_SoVITS/configs/s1longer-v2.yaml").read_text(encoding="utf-8"))
    batch = a.batch if is_half else max(1, a.batch // 2)
    _, s1 = PRETRAINED[a.version]
    if not is_half:
        data["train"]["precision"] = "32"
    data["train"].update({
        "batch_size": batch, "epochs": a.gpt_epochs, "save_every_n_epoch": a.gpt_epochs,
        "if_save_every_weights": True, "if_save_latest": True, "if_dpo": False,
        "half_weights_save_dir": str(gpt_dir), "exp_name": a.voice,
    })
    data["pretrained_s1"] = s1
    data["train_semantic_path"] = str(opt_dir / "6-name2semantic.tsv")
    data["train_phoneme_path"] = str(opt_dir / "2-name2text.txt")
    data["output_dir"] = str(opt_dir / f"logs_s1_{a.version}")
    cfg_path = tmp / "tmp_s1.yaml"
    cfg_path.write_text(yaml.dump(data, default_flow_style=False), encoding="utf-8")
    # 윈도우: s1_train.py가 GPU 1개에도 DDP(gloo)를 써서 죽는다 → 단일 GPU 실행기로 감싼다
    script = str(S1_SINGLE) if sys.platform == "win32" else "GPT_SoVITS/s1_train.py"
    # FORCE_COLOR: 진행 막대(rich)가 파이프로 내보낼 때도 중간 진행을 찍게 한다 (색 코드는 run()이 지움)
    run(a.python, script, repo,
        {"version": a.version, "hz": "25hz", "_CUDA_VISIBLE_DEVICES": "0", "FORCE_COLOR": "1"},
        ["--config_file", str(cfg_path)], watch=EpochWatch(a.progress == "json", "gpt", "GPT 학습", a.gpt_epochs))


def latest(folder: Path, prefix: str, suffix: str) -> Path:
    files = [p for p in folder.glob(f"{prefix}*{suffix}") if p.is_file()]
    if not files:
        fail(f"학습 결과가 없습니다: {folder}/{prefix}*{suffix}")
    return max(files, key=lambda p: p.stat().st_mtime)


def step_export(a, repo: Path, list_path: Path, paths: Paths) -> None:
    sovits = latest(paths.sovits_dir, f"{a.voice}_", ".pth")
    gpt = latest(paths.gpt_dir, f"{a.voice}-", ".ckpt")

    # 참고 음성: 지정한 것, 없으면 학습 목록의 첫 녹음. 언어는 학습 목록에 적힌 것 (prepare_data --language)
    first = list_path.read_text(encoding="utf-8").splitlines()[0].split("|")
    ref_audio = Path(a.ref_audio) if a.ref_audio else Path(first[0])
    ref_text = a.ref_text or first[3]

    dst = Path(a.out).resolve() if a.out else SPEAK_MODELS / a.export_name
    if (dst / "model.json").exists():
        fail(f"이미 있는 모델 폴더입니다: {dst} (덮어쓰지 않습니다. --export-name이나 --out으로 다른 곳을 주세요)")
    dst.mkdir(parents=True, exist_ok=True)
    for src in (sovits, gpt):
        shutil.copy2(src, dst / src.name)
    shutil.copy2(ref_audio, dst / "ref.wav")
    spec = {
        "format": MODEL_FORMAT,
        "engine": "gptsovits",
        "engine_repo": Path(os.path.relpath(repo, dst)).as_posix(),
        "language": first[2],  # 참고 음성(=학습 녹음)의 언어. 읽을 글의 언어는 실행할 때 따로 고를 수 있다
        "gpt": gpt.name,
        "sovits": sovits.name,
        "ref_audio": "ref.wav",
        "ref_text": ref_text,
        "device": "cpu",
    }
    if a.zip:
        # 다른 컴퓨터에서 쓸 모델이라 이 컴퓨터의 엔진 경로는 넣지 않는다 (앱이 자기 엔진 위치를 씀)
        del spec["engine_repo"]
    (dst / "model.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n내보내기 완료: {dst}\n  GPT    {gpt.name}\n  SoVITS {sovits.name}")
    if a.zip:
        make_zip(dst, Path(a.zip).resolve())
    else:
        print(f"실행: cd tts-speak && python speak.py {dst.name}")


def make_zip(src: Path, zip_path: Path) -> None:
    """모델 폴더를 zip 하나로 묶는다. 다 쓴 뒤에 이름을 바꿔서, 반쯤 쓴 zip이 보이지 않게 한다."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    part = zip_path.with_name(zip_path.name + ".part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(src.iterdir()):
            if f.is_file():
                z.write(f, f.name)
    part.replace(zip_path)
    print(f"zip: {zip_path} ({zip_path.stat().st_size / 1e6:.0f}MB)")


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
    ap.add_argument("--prepared", help="prepare_data가 만든 폴더 (train.list + wavs/, 기본: output/gptsovits/<voice>)")
    ap.add_argument("--work", help="학습 중간물·가중치를 둘 폴더 (서버용, 기본: 엔진 폴더 안)")
    ap.add_argument("--out", help="모델 폴더를 내보낼 곳 (기본: tts-speak/models/<export-name>)")
    ap.add_argument("--zip", help="모델 폴더를 이 zip으로도 묶는다 (engine_repo는 빼고)")
    ap.add_argument("--progress", choices=["text", "json"], default="text", help="json: 서버 워커용 진행 줄 출력")
    a = ap.parse_args()
    a.export_name = a.export_name or f"{a.voice}_trained"

    cfg = load_config()
    # 엔진 위치: 환경 변수 TTS_GPTSOVITS_REPO (도커 이미지 등) → config.toml
    env_repo = os.environ.get("TTS_GPTSOVITS_REPO")
    repo = Path(env_repo).resolve() if env_repo else rel(cfg["engines"]["dir"]) / cfg["engines"]["gptsovits"]["folder"]
    if not (repo / "GPT_SoVITS").is_dir():
        fail(f"GPT-SoVITS가 없습니다: {repo} (setup_engines.py)")
    data_dir = Path(a.prepared).resolve() if a.prepared else rel(cfg["output"]["dir"]) / "gptsovits" / a.voice
    list_path = data_dir / "train.list"
    if not list_path.exists():
        fail(f"학습 목록이 없습니다: {list_path} (prepare_data.py --voice {a.voice} --engine gptsovits)")
    paths = make_paths(a, repo)
    show = a.progress == "json"

    is_half = cuda_available(a.python)
    print(f"GPT-SoVITS {a.version}, 장치 {'cuda (반정밀도)' if is_half else 'cpu'}, 목소리 {a.voice}")

    steps = [a.only] if a.only else list(STEPS)
    progress(show, "start", device="cuda" if is_half else "cpu", version=a.version)
    if "prepare" in steps:
        step_prepare(a, repo, paths.opt_dir, list_path, data_dir / "wavs", is_half)
    if "sovits" in steps:
        progress(show, "sovits", label="SoVITS 학습", epochs=a.sovits_epochs)
        step_sovits(a, repo, paths.opt_dir, is_half, paths.tmp, paths.sovits_dir)
    if "gpt" in steps:
        progress(show, "gpt", label="GPT 학습", epochs=a.gpt_epochs)
        step_gpt(a, repo, paths.opt_dir, is_half, paths.tmp, paths.gpt_dir)
    if "export" in steps:
        progress(show, "export", label="내보내기")
        step_export(a, repo, list_path, paths)
    progress(show, "done")


if __name__ == "__main__":
    main()
