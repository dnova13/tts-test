# tts-speak — 실행 앱

키보드로 친 글을 목소리로 읽는다. 맥·윈도우에서 CPU로 돈다.

```
> 안녕하세요, 오늘 날씨 좋네요   (Enter)
  ▶ 재생 중... (0.40초 만에 생성, 소리 2.1초, RTF 0.19)
>
```

## 설치

```
python -m venv .venv
(맥) source .venv/bin/activate      (윈도우) .venv\Scripts\activate
pip install -r requirements.txt
```

엔진은 쓸 것만 추가로 설치한다. 두 엔진은 패키지 버전이 부딪혀서 **가상환경을 따로** 만든다 (`.venv-melo`, `.venv-gptsovits`).

| 엔진 | 설치 |
|---|---|
| system | 없음 (맥 `say`, 윈도우 내장 음성) |
| melo | 아래 "MeloTTS 설치" |
| gptsovits | 아래 "GPT-SoVITS 설치" |

### MeloTTS 설치 (맥에서 확인, 2026-12-08)

```
python -m venv .venv-melo          # Python 3.11
pip install -r requirements.txt
pip install -e ../tts-train/engines/MeloTTS
python -m unidic download
pip install "setuptools<81"        # 옛 librosa가 pkg_resources를 씀
pip uninstall -y mecab-python3     # 아래 설명
pip install python-mecab-ko
```

- **mecab 충돌**: 일본어용 `MeCab`(mecab-python3)과 한국어용 `mecab`(python-mecab-ko) 폴더 이름이 대소문자만 달라서, 맥·윈도우에서는 한 폴더로 겹친다. 한국어용만 설치하고 일본어용은 `engines/melo.py`가 빈 모듈로 대신한다 (한국어 전용).
- 한국어 발음 변환기(g2pkk)는 python-mecab-ko가 없으면 처음 실행 때 스스로 pip 설치를 한다. 미리 깔아 둔다.
- 첫 실행 때 사전 학습 모델과 한국어 BERT를 Hugging Face에서 받아서 오래 걸린다 (맥에서 첫 문장 47초).

### GPT-SoVITS 설치 (맥에서 확인, 2026-12-08)

```
python -m venv .venv-gptsovits     # Python 3.11
pip install -r requirements.txt
pip install cmake opencc            # opencc는 소스 빌드가 실패해서 미리 만들어진 것으로
pip install torch torchaudio torchcodec --index-url https://download.pytorch.org/whl/cpu
pip install -r <GPT-SoVITS 요구 목록에서 '--no-binary=opencc' 줄을 뺀 것>
pip install resampy
```

- ffmpeg가 시스템에 있어야 한다 (torchcodec이 FFmpeg 라이브러리를 씀). 맥: `brew install ffmpeg`.
- 사전 학습 모델(약 4.3GB), G2PWModel(약 560MB)을 GPT-SoVITS 공식 Hugging Face에서 받아 `GPT_SoVITS/pretrained_models`, `GPT_SoVITS/text/G2PWModel`에 푼다. `nltk_data.zip`은 가상환경 폴더(`sys.prefix`)에 푼다. (주소는 GPT-SoVITS `install.sh` 참고)

## 학습 서버에서 모델 받기

```
python fetch_model.py --server https://tts.example.com --list
python fetch_model.py --server https://tts.example.com --job <작업ID> --name myvoice
python fetch_model.py --zip 받은파일.zip --name myvoice     # 웹 화면에서 받은 zip
```

- `models/<이름>/`에 풀린다. 이미 있으면 덮어쓰지 않는다.
- 받은 모델의 `model.json`에는 `engine_repo`가 없다. GPT-SoVITS 코드는 `TTS_GPTSOVITS_REPO` 또는 `../tts-train/engines/GPT-SoVITS`를 쓴다.
- 서버는 VPN(Tailscale)이나 Cloudflare Access 뒤에 있다. VPN이면 연결만 돼 있으면 되고, Access면 `CF_ACCESS_CLIENT_ID`, `CF_ACCESS_CLIENT_SECRET`(서비스 토큰)을 환경 변수로 둔다.

## 화면 앱 (GUI)

```
source .venv-gptsovits/bin/activate     # 윈도우: .venv-gptsovits\Scripts\activate
python gui.py                            # 모델은 화면에서 고름
python gui.py nishow_trained             # 이 모델을 바로 불러옴
```

- **읽기 탭**: 모델 고르기 → 불러오기 → 글 입력 → 읽기(Ctrl+Enter, 맥 ⌘+Enter). 멈춤은 Esc.
- **학습 탭** (`.venv-gptsovits`에서만): `tts-train/data/<이름>/`(metadata.csv + wavs/)을 고르고 학습 시작.
  - 데이터 정리(`prepare_data.py`) → 학습·내보내기(`train_gptsovits.py`)를 차례로 돌리고 기록 창에 보여 준다. CLI와 같은 코드다.
  - 학습 횟수(SoVITS·GPT), batch, 기본 모델 버전을 고를 수 있다. 끝나면 읽기 탭 목록에 새 모델이 들어간다.
  - 이미 있는 모델 이름은 시작 전에 막는다. 같은 녹음 폴더의 이전 학습 기록이 있으면 물어보고 `_to_delete/`로 옮긴 뒤 처음부터 학습한다.
  - 멈춤은 아래에서 도는 GPT-SoVITS 학습 프로세스까지 끝낸다.
  - 언어는 아직 한국어(`ko`)만 된다.
- 속도(0.5~2배), "wav로 저장"(→ `out/gui/`), 아래 기록 창에 생성 시간·RTF가 나온다.
- 모델 엔진에 맞는 가상환경에서 실행한다. 다른 엔진 모델을 고르면 불러오기 오류가 기록 창에 나온다.
- PySide6(Qt)를 쓴다: `pip install PySide6-Essentials`. pyenv Python에는 tkinter가 없어서 Qt로 했다.
- 작업 스레드는 계속 살아 있는 Python 스레드 하나(스택 64MB)이고, 화면은 큐로 일을 넘긴다.
  - 맥: 기본 스택(512KB)으로 모델을 불러오면 SIGBUS로 죽어서 64MB로 늘렸다.
  - 윈도우: QThread에 시그널로 슬롯을 부르는 방식은 읽기에서 무한 로딩(GIL 교착)이나 힙 손상으로 죽었다 (2026-12-09). 그래서 이 방식을 쓴다.
- GPT-SoVITS 엔진은 참고 음성을 torchcodec(ffmpeg) 대신 soundfile로 읽는다. 그래서 실행 앱은 ffmpeg가 없어도 된다 (학습 도구는 여전히 필요).

## 터미널 앱 실행

```
python speak.py                  # 컴퓨터 내장 목소리 (models/system)
python speak.py --list           # 모델 목록
python speak.py myvoice          # models/myvoice
python speak.py myvoice --save out   # 만든 소리를 out/에 wav로도 저장
python speak.py myvoice --lang ko    # 읽을 글의 언어 (ko/ja/en, 기본: 모델이 학습한 언어. GPT-SoVITS만)
```

- `/q` 또는 Ctrl+C(입력 중)로 끝낸다. 읽는 중 Ctrl+C는 멈춤.
- RTF = 생성 시간 ÷ 소리 길이. 1보다 작으면 소리보다 빨리 만든다.

## 모델 폴더 (학습 도구와의 약속)

```
models/<이름>/
  model.json     engine: system | melo | gptsovits, 그 밖의 설정
  (엔진의 모델 파일들)
```

### system

```json
{ "engine": "system", "voice": "Yuna", "win_rate": 0 }
```

### melo

```json
{ "engine": "melo", "language": "KR", "config": "config.json", "ckpt": "G_10000.pth", "speaker": "myvoice" }
```

`config`, `ckpt`를 빼면 MeloTTS 한국어 사전 학습 모델을 쓴다.

### gptsovits

```json
{
  "engine": "gptsovits",
  "engine_repo": "../../../tts-train/engines/GPT-SoVITS",
  "language": "ko",
  "gpt": "myvoice-e15.ckpt",
  "sovits": "myvoice_e8.pth",
  "ref_audio": "ref.wav",
  "ref_text": "참고 음성에서 말한 문장"
}
```

- `engine_repo`는 모델 폴더 기준 경로다. GPT-SoVITS 코드와 사전 학습 모델이 있어야 한다. 없으면 `TTS_GPTSOVITS_REPO` → `../tts-train/engines/GPT-SoVITS` 순서로 찾는다.
- `format`은 model.json 형식 버전이다 (지금 1).
- 참고 음성은 3~10초 정도의 깨끗한 녹음.

## 구조

| 파일 | 하는 일 |
|---|---|
| `speak.py` | 터미널 앱: 입력 → 엔진 → 재생, 시간 표시, 저장 |
| `gui.py` | 화면 앱 (PySide6). 읽기·학습 탭. 무거운 일은 작업 스레드에서 |
| `train_tab.py` | 화면 앱의 학습 탭. 학습 도구 명령을 QProcess로 차례로 돌림 |
| `fetch_model.py` | 학습 서버(또는 zip)에서 모델 받아 `models/`에 풀기 |
| `audio.py` | 재생·멈춤·wav 저장 (두 앱이 같이 씀) |
| `engines/__init__.py` | `model.json`의 engine으로 엔진 고르기 (쓸 때만 불러옴) |
| `engines/base.py` | 엔진 공통 모양 (`speak(text) → Audio 또는 None`) |
| `engines/system.py` | 컴퓨터 내장 목소리 |
| `engines/melo.py` | MeloTTS (PyTorch) |
| `engines/gptsovits.py` | GPT-SoVITS (PyTorch, 공식 `TTS_infer_pack` 사용) |

새 엔진은 `engines/`에 파일 하나를 더하고 `ENGINES`에 이름을 등록한다.

## 확인 상태 (맥북 M4 Pro, CPU, 2026-12-08)

| 모델 | 엔진 | 결과 |
|---|---|---|
| `system` | 맥 Yuna | 됨 |
| `my_voice` | GPT-SoVITS 사전 학습 모델 + 내 목소리 참고 음성 6.4초 (학습 없음) | 됨. 첫 문장 5.1초(준비 포함), 이후 RTF 0.27~1.0 |
| `melo_kr` | MeloTTS 한국어 기본 목소리 | 됨. 첫 문장 47초(모델 받기), 이후 RTF 0.22 |

- 짧은 문장일수록 RTF가 커진다 (준비 시간이 상대적으로 큼).
- 윈도우에서는 아직 시험하지 않았다.
- 만든 소리는 `out/`에 있다 (`--save`).
