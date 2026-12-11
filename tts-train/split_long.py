"""긴 녹음 나누기: 녹음 하나 + 스크립트 → 강제 정렬 → 쉬는 곳에서 조각 → 받아쓰기로 대조 검사.

GPT-SoVITS는 녹음 하나가 54초(SoVITS는 실제로 약 38초)를 넘으면 학습에서 뺀다. 공식 흐름도 학습 전에 자른다.
그래서 MAX_SEC(15초)보다 긴 녹음은 여기서 조각으로 나누고, 조각마다 스크립트의 그 부분을 붙인다.

  1. 스크립트 해석     [hh:mm:ss] / [mm:ss] 시작, [시작 ~ 끝] 범위 (선택). ( ) 안과 시각이 아닌 [ ]는 메모로 뺀다
  2. 강제 정렬         스크립트를 로마자로 바꿔 녹음 위에 순서대로 배치 (torchaudio MMS_FA)
                      시각이 있으면 그 구간끼리 따로 정렬한다 (어긋남이 다른 구간으로 번지지 않음)
  3. 자르기           단어 사이 쉬는 곳에서 3~12초 (최대 15초). 줄·문장 부호 자리를 우선
  4. 검사             조각마다 받아쓰기(faster-whisper)를 돌려 붙인 문장과 비교. 많이 다르거나 앞뒤에 스크립트에 없는
                      말이 있으면 그 조각은 학습에서 뺀다. 받아쓰기는 문장을 만드는 데 쓰지 않고 확인에만 쓴다

언어: ko(한국어) / ja(일본어, pyopenjtalk로 한자 읽기) / en(영어). 섞인 언어 자동 판별(auto)은 쓰지 않는다.
모델은 처음 한 번 받는다: 정렬 약 1.2GB(TORCH_HOME), 받아쓰기 약 1.6GB(HF_HOME).

설정 (환경 변수):
  TTS_ASR_MODEL       받아쓰기 모델 (기본 large-v3-turbo)
  TTS_SPLIT_MIN_SIM   붙인 문장과 받아쓰기의 최소 일치율 (기본 0.8)
"""

from __future__ import annotations

import difflib
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

MAX_SEC = 15.0                     # 이보다 긴 녹음은 나눈다
MAX_LONG_SEC = 20 * 60             # 나눌 수 있는 녹음 하나의 최대 길이
CLIP_MIN, CLIP_TARGET, CLIP_MAX = 3.0, 12.0, 15.0
ANCHOR_MARGIN = 3.0                # 적힌 시각의 오차 여유 (초). 사람이 적은 시각은 1~2초씩 틀린다
ANCHOR_MIN_REGION = 20.0           # 시각으로 나눈 정렬 구간의 최소 길이. 너무 잘게 나누면 경계에서 문장이 잘린다
EDGE_EXTRA = 2                     # 조각 앞뒤에 스크립트에 없는 말이 이만큼(로마자 글자 수) 있으면 뺀다
EDGE_SOLID = 3                     # 앞뒤 끝을 정할 때 이만큼 이어서 같은 부분만 본다 (우연히 한 글자 같은 것은 무시)
SR = 16000                         # 정렬·받아쓰기 입력

TIME = r"(?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d+)?"
MARK_RE = re.compile(rf"\[\s*({TIME})\s*(?:[~\-–]\s*({TIME})\s*)?\]")
NOTE_RE = re.compile(r"\([^()]*\)|\[[^\[\]]*\]")  # 시각 표시를 뺀 뒤에 남은 [ ]도 메모로 본다


class ScriptError(ValueError):
    """스크립트 형식 오류 (사용자에게 그대로 보여 준다)."""


# ---------- 1. 스크립트 해석 ----------
@dataclass
class Block:
    text: str
    start: float | None = None
    end: float | None = None


def parse_time(s: str) -> float:
    parts = [float(p) for p in s.split(":")]
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec


def parse_script(text: str) -> list[Block]:
    """시각 표시로 구간을 나눈다. 시각 없이 이어지는 글은 바로 앞 구간에 붙는다."""
    blocks: list[Block] = []
    pos, cur = 0, Block("")
    for m in MARK_RE.finditer(text):
        cur.text += text[pos:m.start()]
        blocks.append(cur)
        start = parse_time(m.group(1))
        end = parse_time(m.group(2)) if m.group(2) else None
        if end is not None and end <= start:
            raise ScriptError(f"시각 범위가 거꾸로입니다: {m.group(0)}")
        cur, pos = Block("", start, end), m.end()
    cur.text += text[pos:]
    blocks.append(cur)
    for b in blocks:
        b.text = " ".join(NOTE_RE.sub(" ", b.text).split())
    blocks = [b for b in blocks if b.text]
    starts = [b.start for b in blocks if b.start is not None]
    if starts != sorted(starts):
        raise ScriptError("시각이 앞뒤로 뒤섞여 있습니다. 순서대로 적어 주세요")
    if not blocks:
        raise ScriptError("시각과 메모를 빼면 문장이 없습니다")
    return blocks


def fit_times(blocks: list[Block], total: float) -> None:
    """적힌 시각을 녹음 길이에 맞춘다.
    - 끝 시각이 녹음보다 길면 그 끝 시각은 무시한다 (시작 위치만 보고 녹음 끝까지에서 찾는다).
      사람이 적은 끝 시각은 틀리기 쉽다 (예: 60초 녹음에 [00:57 ~ 01:02]).
    - 시작 시각이 녹음 끝을 넘으면 찾을 곳이 없으므로 오류 (조금(ANCHOR_MARGIN 이내) 넘는 것은 녹음 끝 근처로 본다)."""
    for b in blocks:
        if b.start is not None:
            if b.start > total + ANCHOR_MARGIN:
                raise ScriptError(f"스크립트의 시작 시각({b.start:.0f}초)이 녹음 길이({total:.0f}초)를 넘습니다. "
                                  "시각을 확인하세요")
            b.start = min(b.start, max(0.0, total - 0.5))
        if b.end is not None and (b.end > total or (b.start is not None and b.end <= b.start)):
            b.end = None


def plain_text(text: str) -> str:
    """학습에 쓸 문장: 시각 표시와 메모를 뺀 원문."""
    return " ".join(b.text for b in parse_script(text))


# ---------- 2. 정렬용 로마자 ----------
CHO = ["g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s", "ss", "", "j", "jj", "ch", "k", "t", "p", "h"]
JUNG = ["a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa", "wae", "oe", "yo", "u", "wo", "we", "wi",
        "yu", "eu", "ui", "i"]
JONG = ["", "k", "k", "k", "n", "n", "n", "t", "l", "k", "m", "l", "l", "l", "p", "l", "m", "p", "p", "t", "t",
        "ng", "t", "t", "k", "t", "p", "t"]
KO_DIGITS = "영일이삼사오육칠팔구"
EN_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
           "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
EN_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def ko_number(n: int) -> str:
    """한자어 수 읽기 (2002 → 이천이)."""
    if n == 0:
        return "영"
    out = []
    for unit, name in ((10**8, "억"), (10**4, "만"), (1000, "천"), (100, "백"), (10, "십")):
        q, n = divmod(n, unit)
        if q:
            out.append(("" if q == 1 and unit < 10**4 else ko_number(q)) + name)
    if n:
        out.append(KO_DIGITS[n])
    return "".join(out)


def en_number(n: int) -> str:
    if n < 20:
        return EN_ONES[n]
    if n < 100:
        return EN_TENS[n // 10] + ("" if n % 10 == 0 else " " + EN_ONES[n % 10])
    for unit, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand"), (100, "hundred")):
        if n >= unit:
            q, r = divmod(n, unit)
            return en_number(q) + " " + name + ("" if r == 0 else " " + en_number(r))
    return str(n)


def romanize(text: str, lang: str) -> str:
    """정렬 모델이 아는 글자(a-z, ')로 바꾼다. 소리 나는 대로 대략 맞추면 된다 (정렬이 나머지를 메운다)."""
    if lang == "ja":
        import pyopenjtalk  # GPT-SoVITS 환경에 있음 (일본어 사전 필요)

        phones = pyopenjtalk.g2p(text).split() if text.strip() else []
        out = "".join({"N": "n", "cl": "", "pau": ""}.get(p, p) for p in phones).lower()
    elif lang == "en":
        out = re.sub(r"\d+", lambda m: " " + en_number(int(m.group())) + " ", text).lower()
    else:  # ko
        text = re.sub(r"\d+", lambda m: ko_number(int(m.group())), text)
        chars = []
        for ch in text:
            code = ord(ch) - 0xAC00
            if 0 <= code < 11172:
                chars.append(CHO[code // 588] + JUNG[(code % 588) // 28] + JONG[code % 28])
            else:
                chars.append(ch.lower())
        out = "".join(chars)
    return re.sub(r"[^a-z']", "", out)


def tokenize(text: str, lang: str) -> list[str]:
    """자를 수 있는 단위. 한국어·영어는 띄어쓰기, 일본어는 문장 부호·공백 (띄어 쓰지 않으므로)."""
    if lang == "ja":
        return re.findall(r"[^、。！？!?,.\s　]+[、。！？!?,.]*", text)
    return text.split()


# ---------- 3. 정렬 ----------
@dataclass
class Token:
    text: str          # 원문 (결과 문장에 쓴다)
    roman: str
    block: int
    start: float = 0.0
    end: float = 0.0
    score: float = 0.0
    bad: str = ""      # 정렬 실패 이유


@dataclass
class Clip:
    start: float
    end: float
    text: str
    ok: bool = True
    reason: str = ""
    asr: str = ""
    sim: float | None = None
    tokens: list[Token] = field(default_factory=list, repr=False)

    @property
    def seconds(self) -> float:
        return self.end - self.start


def load_audio(path: Path, ffmpeg: str, sr: int = SR):
    """ffmpeg로 모노 float32 배열을 읽는다 (mp3·m4a 등 모두)."""
    import numpy as np

    cmd = [ffmpeg, "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    data = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(data, dtype=np.float32).copy()


_aligner: dict = {}


def aligner():
    if not _aligner:
        import torchaudio

        bundle = torchaudio.pipelines.MMS_FA
        # star(*): 스크립트에 없는 말을 받아 주는 칸. 구간 앞뒤에 두어 여유 구간의 다른 말을 흡수한다
        _aligner.update(model=bundle.get_model(with_star=True).eval(), tokenizer=bundle.get_tokenizer(),
                        align=bundle.get_aligner())
    return _aligner


def emission_for(wave):
    """녹음 전체의 글자 점수. 길면 30초씩 나눠 계산한다 (한 번에 넣으면 메모리가 크게 든다)."""
    import torch

    a = aligner()
    hop, chunk, ctx = 320, 30 * SR, SR  # 프레임 = 320샘플 = 0.02초
    pieces = []
    with torch.inference_mode():
        for s in range(0, len(wave), chunk):
            lo, hi = max(0, s - ctx), min(len(wave), s + chunk + ctx)
            em, _ = a["model"](torch.from_numpy(wave[lo:hi]).unsqueeze(0))
            em = em[0]
            left = (s - lo) // hop
            keep = (min(s + chunk, len(wave)) - s) // hop
            pieces.append(em[left:left + keep])
    return torch.cat(pieces)


def regions_for(blocks: list[Block], total: float) -> list[tuple[list[int], float, float]]:
    """따로 정렬할 범위. 적힌 시작 시각에서 나누되, 구간이 ANCHOR_MIN_REGION보다 짧으면 다음 구간과 합친다.
    적힌 시각은 대략값으로만 쓴다 (앞뒤 ANCHOR_MARGIN초 여유). 시각 없는 줄은 앞 구간에 붙는다."""
    groups: list[list[int]] = []
    for i, b in enumerate(blocks):
        if b.start is not None and groups and blocks[groups[-1][0]].start is not None \
                and b.start - blocks[groups[-1][0]].start < ANCHOR_MIN_REGION:
            groups[-1].append(i)  # 앞 구간이 아직 짧다 → 합친다
        elif b.start is not None or not groups:
            groups.append([i])
        else:
            groups[-1].append(i)
    out = []
    for g, idx in enumerate(groups):
        first, last = blocks[idx[0]], blocks[idx[-1]]
        lo = first.start - ANCHOR_MARGIN if first.start is not None else 0.0
        if last.end is not None:
            hi = last.end + ANCHOR_MARGIN
        elif g + 1 < len(groups):
            hi = blocks[groups[g + 1][0]].start + ANCHOR_MARGIN
        else:
            hi = total
        out.append((idx, max(0.0, lo), min(total, hi)))
    return out


def align(tokens: list[Token], blocks: list[Block], emission, total: float) -> None:
    """토큰마다 시작·끝 시각을 채운다. 정렬이 안 된 구간의 토큰은 bad에 이유를 적는다."""
    a = aligner()
    fps = emission.size(0) / total
    for idx, lo, hi in regions_for(blocks, total):
        toks = [t for t in tokens if t.block in idx]
        if not toks:
            continue
        f0, f1 = int(lo * fps), max(int(lo * fps) + 1, int(hi * fps))
        try:
            spans = a["align"](emission[f0:f1], a["tokenizer"](["*"] + [t.roman for t in toks] + ["*"]))[1:-1]
        except Exception as e:  # noqa: BLE001  구간이 너무 짧거나(글자 수 > 프레임 수) 하면 정렬이 안 된다
            for t in toks:
                t.bad = f"정렬 실패 ({lo:.0f}~{hi:.0f}초 구간: {e})"
            continue
        for t, s in zip(toks, spans):
            frames = sum(x.end - x.start for x in s)
            t.start, t.end = (f0 + s[0].start) / fps, (f0 + s[-1].end) / fps
            t.score = sum(x.score * (x.end - x.start) for x in s) / max(1, frames)
    # 구간끼리 겹치면 (적힌 시각이 많이 틀림) 그 경계의 토큰을 믿지 않는다
    prev = None
    for t in tokens:
        if t.bad:
            continue
        if prev is not None and t.start < prev.end - 0.3:
            t.bad = prev.bad = "앞 구간과 시각이 겹침 (적힌 시각 확인)"
        prev = t


# ---------- 4. 자르기 ----------
def cut(tokens: list[Token], total: float, sep: str = " ") -> list[Clip]:
    """정렬된 토큰을 쉬는 곳에서 조각으로 묶는다. 정렬이 안 된 토큰은 따로 뺀 조각(ok=False)으로 남긴다."""
    clips: list[Clip] = []
    runs: list[list[Token]] = []
    for t in tokens:
        if runs and bool(runs[-1][-1].bad) == bool(t.bad):
            runs[-1].append(t)
        else:
            runs.append([t])
    for run in runs:
        if run[0].bad:
            clips.append(Clip(0, 0, sep.join(t.text for t in run), ok=False, reason=run[0].bad, tokens=run))
            continue
        a = 0
        while a < len(run):
            best, best_val = None, float("-inf")
            for b in range(a, len(run)):
                dur = run[b].end - run[a].start
                if dur > CLIP_MAX and b > a:
                    break
                last = b + 1 == len(run)
                if dur < CLIP_MIN and not last:
                    continue
                gap = 9.9 if last else run[b + 1].start - run[b].end
                val = gap
                if last or run[b + 1].block != run[b].block:
                    val += 0.3  # 줄(구간)이 바뀌는 자리
                if re.search(r"[.!?,。、！？]$", run[b].text):
                    val += 0.2
                if dur > CLIP_TARGET:
                    val -= 0.5
                if val > best_val:
                    best, best_val = b, val
            best = a if best is None else best
            toks = run[a:best + 1]
            clips.append(Clip(toks[0].start, toks[-1].end, "", tokens=toks))
            a = best + 1
    # 자르는 점: 앞뒤 단어 사이 쉼의 가운데 (최대 0.2초 여유)
    good = [c for c in clips if c.ok]
    for i, c in enumerate(good):
        prev_end = good[i - 1].end if i > 0 else 0.0
        next_start = good[i + 1].start if i + 1 < len(good) else total
        c.start, c.end = (max(prev_end, c.start - 0.2, (prev_end + c.start) / 2) if i else max(0.0, c.start - 0.2),
                          min(next_start, c.end + 0.2, (c.end + next_start) / 2))
    for c in clips:
        if c.ok:
            c.text = sep.join(t.text for t in c.tokens)
    return clips


# ---------- 5. 받아쓰기 대조 ----------
_asr: dict = {}


def asr_model():
    if "model" not in _asr:
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            _asr["model"] = None
        else:
            name = os.environ.get("TTS_ASR_MODEL", "large-v3-turbo")
            _asr["model"] = WhisperModel(name, device="cpu", compute_type="int8")
    return _asr["model"]


def compare(script: str, heard: str, lang: str) -> tuple[float, int, int]:
    """(일치율, 앞쪽 남는 말, 뒤쪽 남는 말). 로마자로 비교해서 숫자 표기·한자/가나 차이는 무시된다."""
    a, b = romanize(script, lang), romanize(heard, lang)
    if not a or not b:
        return 0.0, len(b), len(b)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    blocks = [m for m in sm.get_matching_blocks() if m.size >= EDGE_SOLID]
    if not blocks:
        return sm.ratio(), len(b), len(b)
    head = blocks[0].b - blocks[0].a                                       # 받아쓰기에만 있는 앞부분
    tail = (len(b) - (blocks[-1].b + blocks[-1].size)) - (len(a) - (blocks[-1].a + blocks[-1].size))
    return sm.ratio(), head, tail


def check(clips: list[Clip], wave, lang: str, log=print) -> None:
    model = asr_model()
    if model is None:
        log("  ! faster-whisper가 없어 받아쓰기 대조 검사를 건너뜁니다")
        return
    min_sim = float(os.environ.get("TTS_SPLIT_MIN_SIM", 0.8))
    for c in clips:
        if not c.ok:
            continue
        segs, _ = model.transcribe(wave[int(c.start * SR):int(c.end * SR)], language=lang, beam_size=5)
        c.asr = " ".join(s.text.strip() for s in segs)
        c.sim, head, tail = compare(c.text, c.asr, lang)
        if c.sim < min_sim:
            c.ok, c.reason = False, f"받아쓰기와 {c.sim:.0%}만 일치 (스크립트와 실제 말이 다름)"
        elif head >= EDGE_EXTRA or tail >= EDGE_EXTRA:
            c.ok, c.reason = False, "조각 " + ("앞" if head >= EDGE_EXTRA else "끝") + "에 스크립트에 없는 말이 있음"


# ---------- 전체 ----------
def plan(src: Path, text: str, lang: str, ffmpeg: str, log=print) -> list[Clip]:
    """긴 녹음 하나를 조각으로 나눈 계획 (시각과 문장, 쓸지 말지). 소리 파일은 만들지 않는다."""
    wave = load_audio(src, ffmpeg)
    total = len(wave) / SR
    blocks = parse_script(text)
    fit_times(blocks, total)
    tokens: list[Token] = []
    for i, b in enumerate(blocks):
        for w in tokenize(b.text, lang):
            r = romanize(w, lang)
            if r:
                tokens.append(Token(w, r, i))
            elif tokens and tokens[-1].block == i:
                tokens[-1].text += ("" if lang == "ja" else " ") + w  # 소리 없는 글자(문장 부호 등)는 앞에 붙인다
    if not tokens:
        raise ScriptError("정렬할 글자가 없습니다 (언어 설정과 스크립트가 맞는지 확인)")
    align(tokens, blocks, emission_for(wave), total)
    clips = cut(tokens, total, "" if lang == "ja" else " ")
    check(clips, wave, lang, log)
    return clips
