"""녹음 데이터를 엔진별 학습 형식으로 정리한다.

입력:
  --voice 이름을 주면   data/<이름>/metadata.csv, data/<이름>/wavs/, 화자 이름 = <이름>
  --data 폴더를 주면    <폴더>/metadata.csv, <폴더>/wavs/, 화자 이름 = --speaker 또는 폴더 이름 (서버용)
  둘 다 안 주면         config.toml의 [data] (data/metadata.csv, data/wavs/, speaker)

  metadata.csv  "파일이름|문장" 한 줄에 하나. '#'로 시작하는 줄은 무시
  wavs/         녹음 파일 (wav 권장. m4a·mp3 등도 ffmpeg가 있으면 됨)

출력 (output/<엔진>/<화자>/, --work 폴더를 주면 <폴더>/<엔진>/):
  wavs/               모노, 엔진 샘플레이트, 16비트 wav (ffmpeg 필요)
  gptsovits: train.list     "wav경로|화자|ko|문장"
  melo:      metadata.list  "wav경로|화자|KR|문장"

사용:
  python prepare_data.py --voice nishow                  # 두 엔진 모두
  python prepare_data.py --voice nishow --engine gptsovits
  python prepare_data.py --voice nishow --check          # 변환 없이 검사만

서버 워커가 부를 때 (작업마다 폴더를 따로 준다):
  python prepare_data.py --data <작업>/upload --work <작업>/work/prepared --engine gptsovits --progress json

목록에는 절대 경로가 들어간다. 컴퓨터를 옮기면 다시 실행한다.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

from common import ENGINES, ROOT, fail, find_exe, load_config, progress, rel

LIST_NAMES = {"gptsovits": "train.list", "melo": "metadata.list"}
MIN_SEC, MAX_SEC = 1.0, 15.0


@dataclass
class Dataset:
    metadata: Path
    wav_dir: Path
    speaker: str


def resolve_dataset(cfg: dict, voice: str | None, data: str | None, speaker: str | None) -> Dataset:
    if data:
        base = Path(data).resolve()
        return Dataset(base / "metadata.csv", base / "wavs", speaker or base.name)
    if voice:
        base = ROOT / "data" / voice
        return Dataset(base / "metadata.csv", base / "wavs", voice)
    d = cfg["data"]
    return Dataset(rel(d["metadata"]), rel(d["wavs"]), d["speaker"])


def output_dir(cfg: dict, engine: str, speaker: str, work: Path | None) -> Path:
    if work:
        return work / engine
    return rel(cfg["output"]["dir"]) / engine / speaker


def read_metadata(path: Path) -> list[tuple[str, str]]:
    if not path.exists():
        fail(f"문장 목록이 없습니다: {path}")
    rows: list[tuple[str, str]] = []
    seen: set[str] = set()
    # utf-8-sig: 윈도우 메모장이 붙이는 BOM도 읽는다
    for no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "|" not in line:
            fail(f"{path.name} {no}번째 줄에 '|'가 없습니다: {line}")
        name, text = (s.strip() for s in line.split("|", 1))
        if not name or not text:
            fail(f"{path.name} {no}번째 줄의 파일이름이나 문장이 비었습니다")
        if "|" in text:
            fail(f"{path.name} {no}번째 줄의 문장에 '|'가 또 있습니다")
        if name in seen:
            fail(f"{path.name} {no}번째 줄: 같은 파일이름이 두 번 나옵니다 ({name})")
        seen.add(name)
        rows.append((name, text))
    if not rows:
        fail(f"{path.name}에 문장이 없습니다")
    return rows


def audio_info(path: Path) -> tuple[int, int, float]:
    """(샘플레이트, 채널 수, 길이 초). 표준 wav는 직접 읽고, 그 밖에는 ffprobe를 쓴다."""
    try:
        with wave.open(str(path), "rb") as w:
            sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        return sr, ch, n / sr
    except (wave.Error, EOFError):
        pass
    ffprobe = find_exe("ffprobe")
    if not ffprobe:
        fail(f"읽을 수 없는 형식입니다: {path.name}. 16비트 PCM wav로 저장하거나 ffmpeg(ffprobe)를 설치하세요")
    cmd = [ffprobe, "-v", "error", "-select_streams", "a:0", "-show_entries",
           "stream=sample_rate,channels:format=duration", "-of", "json", str(path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        fail(f"오디오로 읽을 수 없습니다: {path.name}\n{result.stderr}")
    info = json.loads(result.stdout)
    stream = info["streams"][0]
    return int(stream["sample_rate"]), int(stream["channels"]), float(info["format"]["duration"])


def check(rows: list[tuple[str, str]], wav_dir: Path, min_total: float) -> dict:
    """녹음을 검사하고 요약을 돌려준다. 학습이 안 되는 문제는 멈추고, 품질 문제는 경고만 한다."""
    missing = [name for name, _ in rows if not (wav_dir / name).exists()]
    if missing:
        fail("녹음 파일이 없습니다: " + ", ".join(missing[:10]) + (" ..." if len(missing) > 10 else ""))

    total = 0.0
    short, long_ = [], []
    rates: set[int] = set()
    channels: set[int] = set()
    for name, _ in rows:
        sr, ch, sec = audio_info(wav_dir / name)
        rates.add(sr)
        channels.add(ch)
        total += sec
        if sec < MIN_SEC:
            short.append(name)
        if sec > MAX_SEC:
            long_.append(name)

    print(f"문장 {len(rows)}개, 녹음 합계 {total / 60:.1f}분 ({total:.1f}초), 샘플레이트 {sorted(rates)}, 채널 {sorted(channels)}")
    if short:
        print(f"  ! {MIN_SEC:.0f}초보다 짧음 {len(short)}개: {', '.join(short[:5])}")
    if long_:
        print(f"  ! {MAX_SEC:.0f}초보다 김 {len(long_)}개 (나눠서 녹음 권장): {', '.join(long_[:5])}")
    warnings = []
    if short:
        warnings.append(f"{MIN_SEC:.0f}초보다 짧은 녹음 {len(short)}개")
    if long_:
        warnings.append(f"{MAX_SEC:.0f}초보다 긴 녹음 {len(long_)}개")
    if total < 60:
        print("  ! 녹음이 1분보다 적습니다. 학습은 되지만 효과가 작고, 외워 버릴(과적합) 수 있습니다")
        warnings.append("녹음이 1분보다 적음 (과적합 가능)")
    if total < min_total:
        fail(f"녹음이 너무 적습니다: 합계 {total:.1f}초 (최소 {min_total:.0f}초)")
    return {"clips": len(rows), "seconds": round(total, 1), "warnings": warnings}


def convert(src: Path, dst: Path, sample_rate: int, ffmpeg: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", str(src),
           "-ac", "1", "-ar", str(sample_rate), "-sample_fmt", "s16", str(dst)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        fail(f"ffmpeg 변환 실패: {src.name}\n{result.stderr}")


def out_wav_name(name: str) -> str:
    return Path(name).stem + ".wav"


def build_lines(engine: str, rows: list[tuple[str, str]], out_wavs: Path, speaker: str, cfg: dict) -> list[str]:
    """엔진 학습 목록의 줄들. 두 엔진 모두 '경로|화자|언어|문장' 형식이다."""
    lang = cfg["engines"][engine]["language"]
    return [f"{(out_wavs / out_wav_name(name)).resolve()}|{speaker}|{lang}|{text}" for name, text in rows]


def build(engine: str, rows: list[tuple[str, str]], ds: Dataset, cfg: dict, ffmpeg: str, work: Path | None) -> Path:
    out_dir = output_dir(cfg, engine, ds.speaker, work)
    out_wavs = out_dir / "wavs"
    sample_rate = cfg["engines"][engine]["sample_rate"]
    for name, _ in rows:
        convert(ds.wav_dir / name, out_wavs / out_wav_name(name), sample_rate, ffmpeg)
    list_path = out_dir / LIST_NAMES[engine]
    list_path.write_text("\n".join(build_lines(engine, rows, out_wavs, ds.speaker, cfg)) + "\n", encoding="utf-8")
    print(f"[{engine}] {len(rows)}개, {sample_rate}Hz → {list_path}")
    return list_path


def main() -> None:
    ap = argparse.ArgumentParser(description="녹음 데이터를 엔진별 학습 형식으로 정리")
    ap.add_argument("--voice", help="data/<이름>/ 폴더를 쓴다 (화자 이름도 이것)")
    ap.add_argument("--data", help="metadata.csv와 wavs/가 든 폴더 (서버용, --voice 대신)")
    ap.add_argument("--speaker", help="--data를 쓸 때 화자 이름 (기본: 폴더 이름)")
    ap.add_argument("--work", help="정리 결과를 둘 폴더 (기본: config.toml의 output)")
    ap.add_argument("--min-total", type=float, default=0, help="녹음 합계가 이 초보다 적으면 실패")
    ap.add_argument("--progress", choices=["text", "json"], default="text", help="json: 서버 워커용 진행 줄 출력")
    ap.add_argument("--engine", choices=ENGINES, help="한 엔진만 (기본: 둘 다)")
    ap.add_argument("--check", action="store_true", help="변환 없이 검사만")
    args = ap.parse_args()

    cfg = load_config()
    as_json = args.progress == "json"
    work = Path(args.work).resolve() if args.work else None
    ds = resolve_dataset(cfg, args.voice, args.data, args.speaker)
    rows = read_metadata(ds.metadata)
    summary = check(rows, ds.wav_dir, args.min_total)
    progress(as_json, "check", **summary)
    if args.check:
        return

    ffmpeg = find_exe("ffmpeg")
    if not ffmpeg:
        fail("ffmpeg가 없습니다. 설치하거나 ffmpeg(.exe)를 tts-train 폴더에 두세요")
    for engine in [args.engine] if args.engine else ENGINES:
        progress(as_json, "convert", engine=engine)
        build(engine, rows, ds, cfg, ffmpeg, work)


if __name__ == "__main__":
    main()
