# tts-train — 학습 도구

녹음으로 목소리 모델을 만든다. 학습은 윈도우 NVIDIA 컴퓨터(RTX 5070 주력, 2060 예비)에서 한다.
우리 스크립트는 표준 라이브러리만 써서 맥·윈도우 어디서나 돈다. PyTorch는 각 엔진 설치 때 들어온다.

## 파일

| 파일 | 하는 일 |
|---|---|
| `config.toml` | 데이터 위치, 화자 이름, 엔진별 언어 코드·샘플레이트 |
| `check_env.py` | 운영체제, Python, git·ffmpeg, 받아 둔 엔진, PyTorch·GPU 확인 |
| `setup_engines.py` | GPT-SoVITS, MeloTTS 학습 코드를 `engines/`로 받기 |
| `prepare_data.py` | 녹음 검사 → 엔진별 형식(모노, 샘플레이트, 학습 목록)으로 정리. `--voice 이름`이면 `data/<이름>/` 사용 |
| `train_gptsovits.py` | GPT-SoVITS 학습 전 단계 + 실행 앱으로 내보내기 |
| `gptsovits_s1_single.py` | 윈도우에서 GPT 학습을 GPU 1개로 돌리는 실행기 (`train_gptsovits.py`가 알아서 씀) |
| `data/<이름>/metadata.csv` | 녹음 목록 `파일이름|문장` |
| `data/<이름>/wavs/` | 원본 녹음 |
| `output/<엔진>/<이름>/` | 정리된 학습 데이터 (`train.list` / `metadata.list` + `wavs/`) |

## 순서 (윈도우)

### 0. 준비

- Python 3.10~3.12, git
- ffmpeg: PATH에 두거나 `ffmpeg.exe`를 이 폴더에 둔다
- NVIDIA 드라이버 최신 (RTX 5070은 CUDA 12.8 이상용 PyTorch 필요)

```
python check_env.py
python setup_engines.py
```

### 1. GPT-SoVITS 설치 (윈도우 네이티브)

공식 안내를 따른다. RTX 5070은 `CU128`, 2060은 `CU126`도 된다.

```
cd engines\GPT-SoVITS
pwsh -F install.ps1 --Device CU128 --Source HF
```

- 공식 README에 따르면 `ffmpeg.exe`, `ffprobe.exe`를 GPT-SoVITS 폴더에 두고 VS 재배포 패키지를 설치해야 한다.
- 설치가 끝나면 그 환경에서 `python ..\..\check_env.py`로 GPU가 `cuda`로 잡히는지 확인한다.
- conda가 없으면 install.ps1이 안 돈다. 그때는 venv에 단계를 직접 한다 (CLAUDE.md "윈도우" 절, 2026-12-09).
- 윈도우에서는 한국어 발음 변환기 때문에 `pip install eunjeon`이 꼭 필요하다. 없으면 1A 단계가 조용히 실패한다.

### 2. MeloTTS 설치 (WSL2 먼저)

공식은 Ubuntu + Python 3.9에서만 시험했다. 윈도우에서는 WSL2(Ubuntu)에서 먼저 해 본다.

```
cd engines/MeloTTS
pip install -e .
python -m unidic download
```

- RTX 5070이면 그 뒤 CUDA 12.8용 PyTorch로 바꿔 깔아야 할 수 있다 (MeloTTS의 버전 고정 확인).
- WSL2에서 GPU가 잡히는지 `python check_env.py`로 확인한다.
- 윈도우 네이티브는 일본어용 `MeCab`과 한국어용 `mecab` 폴더가 겹치는 문제가 있다 (맥에서 확인, `tts-speak/README.md`). WSL2를 먼저 쓰는 이유 중 하나다.
- 그 밖의 설치 함정(`setuptools<81` 등)은 `tts-speak/README.md`의 "MeloTTS 설치" 참고.

### 3. 녹음 정리

`data/wavs/`에 녹음을 넣고 `data/metadata.csv`에 `파일이름|문장`을 적은 뒤:

```
python prepare_data.py --check    # 검사만
python prepare_data.py            # 두 엔진 모두 정리
```

- 목록에 절대 경로가 들어간다. 컴퓨터를 옮기면 다시 실행한다.
- 15초가 넘는 녹음은 스크립트에 맞춰 자동으로 나눈다 (`split_long.py`: 강제 정렬 → 쉬는 곳에서 자르기 → 받아쓰기 대조).
  문장 앞에 `[mm:ss]`·`[hh:mm:ss ~ hh:mm:ss]` 시각을 적으면 더 정확하다. 받아쓰기 대조는 faster-whisper가 있을 때만 한다.
- 녹음 언어는 `--language ko|ja|en` (기본: `config.toml`의 엔진별 `language` = 한국어). 한 녹음 묶음은 한 언어로만.
  학습한 언어는 `model.json`의 `language`로 내보내진다.
- WSL2에서 MeloTTS를 쓸 때는 WSL2 안에서 `--engine melo`로 실행해야 경로가 맞는다.

### 4. 학습

- **GPT-SoVITS**: `train_gptsovits.py`가 WebUI의 학습 단계를 명령 하나로 돌리고 실행 앱으로 내보낸다.

  ```
  python prepare_data.py --voice nishow --engine gptsovits
  <GPT-SoVITS가 설치된 python> train_gptsovits.py --voice nishow --batch 2
  ```

  - 단계: 1A 글 특징 → 1B 소리 특징 → 1C 소리 토큰 → SoVITS 학습 → GPT 학습 → `tts-speak/models/<이름>_trained/`로 내보내기
  - `--only prepare|sovits|gpt|export`로 한 단계만, `--version v2Pro`로 기본 모델 버전 변경
  - **같은 이름으로 다시 학습할 때**: `engines/GPT-SoVITS/logs/<이름>/logs_s2_v2`, `logs_s1_v2`가 남아 있으면 이어서 학습하려 한다(이미 끝난 횟수면 건너뜀, GPT는 최신 PyTorch에서 불러오기 실패). 새로 하려면 그 폴더를 옆으로 옮긴다.
  - 맥 CPU에서 6초 데이터로 SoVITS 8회 + GPT 15회가 몇 분 걸렸다 (2026-12-08).
  - 윈도우 RTX 5070 Laptop에서 1분 데이터로 전체 4분 안쪽 (2026-12-09). GPT 학습은 `gptsovits_s1_single.py`를 거쳐 GPU 1개로 돈다.
  - WebUI로 해도 된다: 학습 목록 `output/gptsovits/<이름>/train.list`, 오디오 폴더 `output/gptsovits/<이름>/wavs`.
  - 화면으로 하려면 실행 앱 `gui.py`의 **학습 탭**을 쓴다 (같은 두 명령을 돌림). `tts-speak/README.md` 참고.
- **MeloTTS**: 공식 학습 문서를 따른다. `output/melo/metadata.list`로 `preprocess_text.py`를 돌린 뒤 `train.sh`로 학습한다.

### 서버에서 부를 때 (tts-server 워커)

같은 스크립트를 인자만 바꿔 부른다. 인자를 안 주면 위의 로컬 방식 그대로다.

```
python prepare_data.py --data <작업>/upload --speaker voice --work <작업>/work/prepared \
    --engine gptsovits --min-total 5 --progress json
python train_gptsovits.py --voice voice --prepared <작업>/work/prepared/gptsovits \
    --work <작업>/work/train --out <작업>/work/model --zip <작업>/model.zip --progress json
```

| 인자 | 로컬 (기본) | 서버 |
|---|---|---|
| 녹음 | `data/<이름>/` (`--voice`) | `--data` 폴더 |
| 정리 결과 | `output/<엔진>/<이름>/` | `--work` 폴더 / `--prepared` |
| 학습 중간물·가중치 | 엔진 폴더 `logs/`, `*_weights_v2/` | `--work` 폴더 안 (작업마다 따로, 이어서 학습할 일 없음) |
| 결과 | `tts-speak/models/<이름>_trained/` | `--out` 폴더 + `--zip` (zip은 `engine_repo`를 뺀다) |
| 출력 | 사람이 읽는 글 | `--progress json`: `@progress {"step": ...}` 줄 |
| 실패 | `[오류] 이유` + 종료 코드 1 | 같음 (워커가 `[오류]` 줄을 실패 이유로 씀) |

### 5. 모델 폴더로 내보내기

학습 결과를 실행 앱(`tts-speak/models/<이름>/`)으로 복사하고 `model.json`을 쓴다. 형식은 `tts-speak/README.md`.
(내보내기 스크립트는 4단계를 실제로 돌려 본 뒤 만든다.)

## 결과가 울리거나 발음이 부정확할 때

### 울림 (에코, 물 먹은 듯한 소리)

| 원인 | 설명 | 해 볼 것 |
|---|---|---|
| 참고 음성 | GPT-SoVITS는 참고 음성의 목소리뿐 아니라 녹음 환경(방 울림, 마이크 질감)까지 따라 한다. 내보내기는 학습 목록의 첫 녹음을 자동으로 쓴다 | 가장 깨끗한 5~8초를 골라 `--ref-audio`, `--ref-text`로 지정 |
| 배경음 분리 흔적 | UVR5로 배경음을 빼면 목소리에 잔여물이 남고, 모델이 그것까지 배운다 | 배경음 없는 녹음을 쓴다 |
| 원본의 울림·압축 | 방송 녹음의 방 울림, mp3 압축 | UVR5 `VR-DeEchoDeReverb`로 울림을 한 번 더 뺀 뒤 학습 |

### 발음 부정확

| 원인 | 설명 | 해 볼 것 |
|---|---|---|
| 데이터가 적고 대화체 | 1분 이하, 군말·더듬음("어 이거", "그 그.")이 많으면 발음 규칙을 배우기 어렵다 | 또박또박 읽은 문장 3~10분 |
| 받아쓰기 오류 | 글과 소리가 어긋난 채로 학습한다 (예: 홍명보 → 홍띵봉) | `metadata.csv`를 사람이 한 번 고친다 |
| 한국어 처리가 약함 | 글 특징(BERT)이 중국어 모델이고, 한국어는 발음 변환기(g2pk2)에만 기댄다 | 기본 모델 `--version v2Pro`와 비교 |
| 입력 글 | 사투리·비표준 표기·아주 짧은 문장은 결과가 불안정하다 | 표준어로, 한 문장 이상 넣는다 |
| 학습량 | 데이터가 적으면 횟수가 많아도(외워 버림) 적어도(덜 닮음) 문제 | SoVITS·GPT 횟수를 바꿔 가며 비교 |

### 원인 나누기

1. 같은 문장을 **학습 없이** (사전 학습 모델 + 같은 참고 음성) 만들어 학습한 모델과 비교한다.
   - 학습 없이도 똑같이 나쁘면: 참고 음성이나 GPT-SoVITS 한국어 처리 문제
   - 학습한 쪽만 나쁘면: 학습 데이터나 학습량 문제
2. 참고 음성만 다른 조각으로 바꿔 비교한다. 울림이 줄면 참고 음성 문제다.

### 가장 효과가 큰 것

녹음이다. 조용한 방에서 직접 녹음한 깨끗한 음성 3~10분, 또박또박 읽은 문장이면 울림과 발음이 같이 좋아진다.
