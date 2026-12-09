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

### 5. 모델 폴더로 내보내기

학습 결과를 실행 앱(`tts-speak/models/<이름>/`)으로 복사하고 `model.json`을 쓴다. 형식은 `tts-speak/README.md`.
(내보내기 스크립트는 4단계를 실제로 돌려 본 뒤 만든다.)
