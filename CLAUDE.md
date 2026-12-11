# CLAUDE.md — tts-test

구조 설명은 [README.md](README.md). 이 문서는 작업할 때 고려할 사항이다.

## 작업 방식

- 한국어로, 쉬운 말로 답한다.
- 코드는 사용자가 분명히 시킬 때만 쓴다. 설계·질문 단계에서는 문서만 다룬다.
- 파일을 지우지 않는다. 지워야 하면 `_to_delete/`로 옮긴다.
- 커밋은 사용자가 시킬 때만 한다.

## 맥·윈도우 공통으로 만들기

- 코드는 맥에서 짜고 폴더째 윈도우로 옮겨 학습한다. 둘 다 되게 만든다.
- 스크립트는 Python으로만 쓴다. `.sh`, `.bat`, `.ps1`을 우리 코드로 만들지 않는다 (엔진이 제공하는 것은 예외).
- 경로는 `pathlib`로 다룬다. 구분자(`/`, `\`)를 직접 붙이지 않는다.
- 파일은 UTF-8로 읽고 쓴다. 윈도우 메모장이 붙이는 BOM도 읽을 수 있게 한다 (`utf-8-sig`).
- 학습 목록에 절대 경로를 쓰는 엔진이 있다. 컴퓨터를 옮기면 데이터 정리를 다시 실행하게 한다.
- GPU는 자동으로 고른다: NVIDIA면 `cuda`, 맥이면 `mps`, 없으면 `cpu`.
- 외부 명령(ffmpeg, git)은 PATH에 없을 수 있다. 없으면 무엇을 설치할지 알려 준다.

## 엔진별로 조심할 것

### GPT-SoVITS
- 한국어는 V2부터. 언어 코드는 `ko`.
- 학습 목록 형식: `wav경로|화자|언어|문장`.
- 윈도우 설치는 공식 `install.ps1 --Device CU128` 또는 통합 패키지. ffmpeg.exe·ffprobe.exe와 VS 재배포 패키지가 필요하다.
- 맥 GPU 학습은 품질이 낮다고 공식 문서에 있다. 맥에서는 학습하지 않는다.
- 학습은 여러 단계(텍스트 처리, 특징 추출, SoVITS 학습, GPT 학습)로 나뉜다. 처음에는 공식 WebUI로 하고, 자동화는 그다음에 한다.
- 실행에는 참고 음성과 그 문장이 필요하다. 모델 폴더에 같이 넣는다.

### MeloTTS
- 한국어 언어 코드는 `KR`. 학습 문서는 44100Hz 녹음을 권장한다.
- 학습 목록 형식: `wav경로|화자|언어|문장` (`metadata.list`).
- 공식은 Ubuntu + Python 3.9에서만 시험했다. 윈도우·맥은 Docker를 권한다.
  - 윈도우는 WSL2에서 먼저 시도한다. 네이티브 윈도우는 되면 좋은 것으로 둔다.
  - 학습은 `train.sh`(bash)다. 윈도우 네이티브로 하려면 Python으로 감싸야 한다.
- 설치 때 `python -m unidic download`가 필요하다 (한국어만 써도).
- 일부 컴퓨터에서 학습이 gloo 문제로 멈출 수 있어서 공식 스크립트에 자동 재시작이 들어 있다.

## 컴퓨터별로 조심할 것

- **RTX 5070**: 최신 GPU라 CUDA 12.8 이상용 PyTorch가 필요하다. 옛 PyTorch에 고정된 패키지는 안 돌 수 있다. MeloTTS의 버전 고정을 먼저 확인한다.
- **RTX 2060**: GPU 메모리가 6GB라 한 번에 넣는 양(batch)을 줄인다.
- **맥북 M4 Pro**: 학습하지 않는다. 코드 작성과 실행 앱 시험만 한다. uv는 없다. ffmpeg는 brew로 설치했다 (2026-12-08).

## 맥에서 실행 앱을 시험하며 알게 된 것 (2026-12-08)

- 두 엔진은 실행 앱에서 가상환경을 따로 쓴다 (`tts-speak/.venv-melo`, `.venv-gptsovits`, Python 3.11). 패키지 버전이 부딪힌다.
- **MeloTTS mecab 충돌**: 일본어용 `MeCab`과 한국어용 `mecab` 폴더가 대소문자 구분 없는 파일 시스템(맥·윈도우)에서 겹친다. 공식이 리눅스만 시험한 이유로 보인다.
  - 실행 앱: python-mecab-ko만 설치하고 `engines/melo.py`가 일본어용을 빈 모듈로 대신한다.
  - 윈도우 네이티브 학습에도 같은 문제가 생길 것이다. WSL2(리눅스)면 생기지 않는다.
  - g2pkk는 python-mecab-ko가 없으면 실행 중에 스스로 pip 설치를 한다. 미리 깔아 둔다.
- MeloTTS: 옛 librosa 때문에 `setuptools<81`이 필요하다.
- GPT-SoVITS: `--no-binary=opencc` 소스 빌드가 맥에서 실패했다 (wheel로 설치). `resampy`가 요구 목록에 없는데 필요했다. torchcodec 때문에 시스템 ffmpeg가 필요하다.
- GPT-SoVITS 학습(`train_gptsovits.py`)을 맥 CPU로 시험했다 (nishow 6초 1개).
  - 가중치 저장 폴더(`SoVITS_weights_v2`, `GPT_weights_v2`)는 WebUI가 시작할 때 만든다. 스크립트로 돌리면 없어서 학습 끝 저장이 실패했다 → 스크립트가 만든다.
  - 학습은 `logs/<이름>/logs_s2_*`, `logs_s1_*`의 중간 기록에서 이어서 한다. GPT 중간 기록에는 `PosixPath`가 들어 있어 최신 PyTorch(`weights_only` 기본)가 거부한다. 다시 학습할 때는 그 폴더를 옮긴다.
  - 6초로 학습하면 과적합이 보였다: 한 문장이 14초로 늘어난 결과가 나옴. 학습은 녹음 1분 이상에서 의미가 있다.
- GPT-SoVITS는 `GPT_SoVITS.TTS_infer_pack`을 저장소 루트를 작업 폴더로 두고 불러야 한다 (사전 학습 모델을 상대 경로로 찾음). `engines/gptsovits.py`가 `os.chdir`한다.

## 윈도우에서 알게 된 것 (2026-12-09, RTX 5070 Laptop)

- 이 컴퓨터의 GPU는 **RTX 5070 Laptop, 메모리 8GB**다 (12GB 아님). 드라이버 592.27, compute capability 12.0.
- Python 3.11.9 (pyenv-win). conda·pwsh(PowerShell 7)가 없어서 공식 `install.ps1`은 못 쓴다 (ffmpeg·cmake를 conda로 설치함).
  - 대신 `tts-speak/.venv-gptsovits`(venv)에 install.ps1 단계를 하나씩 직접 했다. 맥과 같은 구조.
- **설치 순서와 함정**
  - torch·torchaudio는 cu128 인덱스, **torchcodec은 cu128 인덱스에 윈도우용이 없어서** PyPI에서 받는다 (1.0.0+cpu). torch 2.11.0+cu128로 GPU가 잡힘.
  - ffmpeg: `winget install Gyan.FFmpeg.Shared` (9.1, 공유 라이브러리판). torchcodec 1.0은 FFmpeg 4~9를 지원. 설치 전에 열린 터미널은 PATH가 안 바뀌어서 torchcodec이 DLL을 못 찾는다 → 터미널을 새로 연다.
  - 요구 목록: `--no-binary=opencc` 줄을 빼고 설치 (맥과 같음), `resampy` 추가. faster-whisper는 `extra-req.txt`를 `--no-deps`로.
  - 사전 학습 모델·G2PW·nltk_data·OpenJTalk 사전은 install.ps1의 HF 주소에서 curl로 받아 풀었다.
  - **g2pk2(한국어 발음)는 윈도우에서 `eunjeon`이 필요**하다. 없으면 `pip install eunjeon`을 스스로 실행하려다 실패하고 1A 단계가 문장마다 실패한다. `pip install eunjeon`(소스 빌드, VS 재배포 패키지 있으면 됨)으로 해결.
- **학습 함정**
  - 1A(1-get-text.py)는 문장마다 실패해도 종료 코드 0으로 끝난다 → SoVITS 학습이 `ZeroDivisionError`(데이터 0개)로 멈춘다. 실패 원인은 1A 로그를 봐야 안다.
  - **GPT 학습(s1_train.py)이 윈도우에서 access violation(0xC0000005)으로 죽는다.** GPU가 1개여도 DDP(gloo)를 강제로 쓰고, gloo가 GPU 텐서를 all_reduce하다 죽음. `USE_LIBUV=0`은 효과 없음(스크립트가 이미 넣음).
    - 해결: DDPStrategy를 `"auto"`(단일 GPU)로 바꾸고, `bucket_sampler`가 `dist.get_rank()`를 부르므로 1-프로세스 gloo 그룹을 미리 만든다. 엔진 코드는 고치지 않고 `tts-train/gptsovits_s1_single.py`로 감쌌다. `train_gptsovits.py`가 윈도우에서 자동으로 쓴다.
    - 실행 때 `[c10d] client socket has failed to connect to [<다른 호스트 이름>]` 경고가 한 줄 나온다. 127.0.0.1을 hosts 파일의 이름으로 바꿔 읽어서 생기는 것으로, 학습에는 영향 없음.
- **녹음 준비 흐름 (유튜브 등 배경음 있는 녹음)**: UVR5(`model_bs_roformer_ep_317_sdr_12.9755`, 1분에 45초, GPU 1.3GB) → `tools/slice_audio.py`(WebUI 기본값 -34 4000 300 10 500 0.9 0.25) → `tools/asr/fasterwhisper_asr.py -l ko -s large-v3`(첫 실행 때 모델 받느라 약 6분, 이후 11조각 11초). 받아쓰기는 고유명사를 틀린다(홍명보→홍띵봉). 사람이 확인한다.
- **학습 결과 (sonyshow, 11조각 57.7초, v2, batch 4, 반정밀도)**
  - 1A~1C 준비 약 45초, SoVITS 8회 약 2분, GPT 15회 약 50초. 합계 4분 안쪽.
  - GPU 메모리: GPT 학습이 약 3.8GB (다른 프로그램 2.3GB 포함 최대 6.2GB / 8GB). SoVITS 학습은 아직 안 잼.
- **실행 앱 (sonyshow_win)**: speak.py로 읽기·재생·wav 저장 됨. system 엔진은 아직 안 해 봄.
  - **gui.py 읽기가 무한 로딩**: QThread 작업자에 시그널로 load/speak 슬롯을 부르면, 읽기에서 GIL 교착(torchcodec 텐서 정리 중)이 났다. torchcodec을 빼니 힙 손상(0xc0000374)으로 바뀌었다. 같은 일을 한 Python 스레드(QThread.run 포함)에서 이어서 하면 문제없었다. PySide6가 슬롯마다 Python 스레드 상태를 새로 만드는 것과 torch가 부딪히는 것으로 추정한다.
    - 해결: 작업 스레드를 `threading.Thread` 하나 + 큐로 바꿈 (스택 64MB는 `threading.stack_size`로 유지). 시그널은 결과 알림에만 쓴다.
    - 덤으로 GPT-SoVITS 엔진의 `torchaudio.load`를 soundfile로 바꿈 → 실행 앱은 ffmpeg 없이 돈다.
  - 맥에서도 위 방식으로 다시 확인해야 한다 (스택 64MB를 threading으로 옮김).
  - CPU: 불러오기 10.6초, RTF 0.80~0.82 (맥 0.27보다 느림).
  - **GPU(cuda, fp32)는 RTF 7~13으로 CPU보다 10배 느리다.** GPU 메모리 약 6GB 사용. 8GB에서 넘쳐 시스템 메모리로 밀리는 것으로 추정. 원인 미확인.

## 학습 서버 (tts-server)

- tts-server는 tts-train을 **import하지 않고 명령으로 실행**한다. 학습은 엔진 전용 가상환경(`TTS_TRAIN_PYTHON`)에서, 서버는 FastAPI만 든 가벼운 가상환경에서 돈다.
- tts-train 스크립트를 고칠 때는 인자 없이 쓰는 로컬 방식과 서버 인자(`--data --work --prepared --out --zip --progress json`)가 둘 다 되게 한다.
- 진행 상황은 `@progress {json}` 한 줄로 낸다. 실패 이유는 `[오류]`로 시작하는 줄 (`common.fail`). 워커가 이 둘을 읽는다.
- 서버 학습은 작업 폴더 안에서만 읽고 쓴다 (엔진 폴더의 `logs/`, `*_weights_*`를 쓰지 않음). 그래서 이어서 학습 문제가 없다.
- 모델 zip의 `model.json`에는 `engine_repo`를 넣지 않는다. 앱이 자기 엔진 위치를 쓴다.
- 서버 자체에는 인증(API 키)이 없다. 접근은 VPN(Tailscale) 또는 Cloudflare Access로만 막는다. 그래서 API는 `127.0.0.1`에서만 받고, 공유기 포트를 열거나 `0.0.0.0`으로 띄우지 않는다.
- 비밀값(Cloudflare 서비스 토큰)은 환경 변수로만. 코드·문서·깃에 넣지 않는다.
- 업로드는 사용자가 보낸 파일이다: 경로 조작, 크기, 확장자를 검사하고 작업 폴더 밖에 쓰지 않는다.
- 도커: 이미지 하나(api·worker 공용), GPU는 worker에만 준다. PyTorch는 `TORCH_INDEX`(cu128 / cpu)로 먼저 깔고 GPT-SoVITS 요구 목록을 깐다. 사전 학습 모델은 이미지에 넣지 않고 볼륨으로 붙인다.
- GPT-SoVITS `2-get-hubert-wav32k.py`는 **작업 폴더(엔진 루트)에 임시 파일**을 쓴다. 엔진 폴더에 쓰기 권한이 없으면 오류를 찍고도 정상 종료해서, 뒤의 SoVITS 학습이 ZeroDivisionError로 엉뚱하게 실패한다. 이미지에서 엔진 폴더를 실행 계정 소유로 두고, `train_gptsovits.py`가 1B 결과를 확인한다.
- 들어보기(`preview.py`)는 실행 앱의 엔진 코드(`tts-speak/engines`)를 그대로 쓴다. 엔진을 고치면 서버 들어보기도 같이 바뀐다. 이미지에는 `tts-speak/engines`, `audio.py`만 넣는다 (`.dockerignore`).
  - 학습과 GPU 메모리가 부딪히지 않게 기본은 CPU. 모델은 하나만 메모리에 두고, 한 번에 하나씩 읽는다.
  - 맥 도커 CPU: 처음 25초(불러오기 포함), 그다음 문장당 4~8초.
- 언어: 작업마다 녹음 언어 하나(ko/ja/en, 화면 순서 한국어·일본어·영어)를 골라 학습한다. `auto`(섞인 언어 자동 판별)는 쓰지 않는다 (사용자 결정, 한자 일본어를 중국어로 봄).
  - `model.json`의 `language`는 참고 음성(학습 녹음)의 언어다. 읽을 글의 언어는 실행할 때 따로 준다 (`speak(text, lang)`, GPT-SoVITS `text_lang`/`prompt_lang`).
  - 일본어는 OpenJTalk 사전이 pyopenjtalk 패키지 폴더에 있어야 한다. 없으면 처음 쓸 때 받으려다 root가 아닌 컨테이너에서 실패한다 → 이미지에 넣었다.
  - 맥 도커 확인 (2026-12-11): 한국어 모델로 일본어·영어 들어보기 됨. 일본어 학습은 준비 단계(1A~1C)까지 확인 (한자 읽기 정상). 일본어 녹음으로 끝까지 학습은 아직.
- 긴 녹음 나누기 (`tts-train/split_long.py`, 2026-12-11): GPT-SoVITS는 녹음 하나가 54초 이상(SoVITS 버킷은 약 38초)이면 학습에서 빼고, 데이터가 0개면 `AssertionError`로 멈춘다. 공식 흐름은 학습 전에 자른다 (윈도우 sonyshow도 잘라서 11조각).
  - 규칙: 15초 초과 → 강제 정렬(torchaudio MMS_FA, star 토큰으로 구간 앞뒤의 스크립트에 없는 말 흡수) → 쉬는 곳에서 3~12초 → 받아쓰기(faster-whisper large-v3-turbo, CPU int8)로 대조. 받아쓰기는 확인에만 쓰고 문장은 스크립트 원문.
  - 대조는 로마자로 비교한다 (숫자 표기·한자/가나 차이 무시). 일치율 0.8 미만, 또는 조각 앞뒤에 스크립트에 없는 말(로마자 2글자 이상, 3글자 이상 이어 맞는 부분 바깥)이 있으면 뺀다. 이 기준은 동생쇼 한 파일로만 맞춰 봤다. 다른 녹음으로 확인해야 한다.
  - 정렬 점수만으로는 어긋난 조각을 못 잡았다 (평균 0.74로 정상처럼 보임). 받아쓰기 대조가 필요하다.
  - 시각 표시는 대략값으로 쓴다: 적힌 시작 시각에서 정렬 구간을 나누되 20초 미만이면 합치고, 앞뒤 3초 여유. 줄마다 ±1.5초로 묶었더니 사람이 적은 시각이 틀려서 11조각 중 2개만 남았다.
  - 적힌 끝 시각이 녹음보다 길면 그 끝 시각은 무시하고 시작 위치만 본다 (사용자 결정. 60초 녹음에 `[00:57 ~ 01:02]`를 거절했던 일). 시작 시각이 녹음 끝을 3초 넘게 넘을 때만 올릴 때 오류.
  - 참고 음성은 학습 목록의 첫 조각이다. 조각은 12초까지 나오는데 GPT-SoVITS 실행은 참고 음성 3~10초만 받는다 ("Reference audio is outside the 3-10 second range", 서버 아르토리아 10.72초). 실행 엔진(`engines/gptsovits.py` `_fit_ref`)이 10초 넘으면 앞 9.9초만 잘라 쓴다 (사용자 결정). 문장은 그대로라 끝이 조금 어긋날 수 있다.
  - 받아쓰기는 똑같은 소리가 반복되면 한 번만 적는다 (같은 영어 문장 5번 이어 붙인 시험에서 31%). 실제 녹음에서는 드물지만 알아 둔다.
- 학습 진행률: `train_gptsovits.py`가 엔진 출력을 읽는다. SoVITS는 tqdm `12/50 [`와 `====> Epoch: N`, GPT(Lightning rich 막대)는 `Epoch e/E ━ i/n`.
  - rich 막대는 파이프로 내보내면 끝에만 찍는다 → GPT 단계에 `FORCE_COLOR=1`을 주고 색 코드는 지운다.
  - tqdm은 줄바꿈 없이 `\r`로만 갱신해서 `@progress`가 그 줄 끝에 붙는다 → 진행 줄 앞에 줄바꿈을 넣는다 (워커는 줄 맨 앞의 `@progress`만 읽음).
  - 전체 %는 단계별 구간(worker.py `STEP_RANGES`, RTX 5070 기록 바탕)으로 추정. 맥 CPU에서는 남은 시간이 실제보다 짧게 나온다.
- 도커 공유 메모리: 기본 64MB라 SoVITS 학습에서 `unable to allocate shared memory(shm)` 오류가 났다 (리눅스 서버, 2026-12-11. 맥 Docker Desktop은 안 남). 학습 데이터 보조 프로세스(SoVITS 4개, GPT 최대 12개 × 미리 읽기 16묶음)가 shm으로 데이터를 넘긴다 → worker `shm_size: 2gb`, preview `1gb`.
- RTX 2060 서버 속도 (동생쇼 5조각, batch 4, 반정밀도): SoVITS 반복 1회 약 20초 (초당 1.3~1.5묶음, 25묶음).
- 시험 입구 nginx는 `allow.conf`(허용 IP)가 없으면 `deploy.py`가 띄우지 않는다. 서버에 인증이 없기 때문이다.
- 맥 CPU에서 확인 (2026-12-10): 업로드(zip, 파일+문장) → 검사 → 대기열 순서 → 학습 → zip → 받기. 나쁜 zip(`../`, metadata 없음) 거절.

## 모델 폴더 약속

- 실행 앱은 모델 폴더의 `model.json`만 보고 엔진을 고른다. 학습 도구는 항상 이 모양으로 내보낸다.
- 두 엔진 모두 ONNX 내보내기가 공식 기능이 아니다. 처음에는 PyTorch 파일을 그대로 쓰고, ONNX는 되는지 확인한 뒤에 바꾼다.
- 실행 앱에 PyTorch가 들어가면 설치가 무거워진다 (수 GB). 이 점을 알고 진행한다.

## 확인 안 된 것 (직접 확인해야 함)

- MeloTTS가 RTX 5070 + 최신 PyTorch에서 학습되는지
- MeloTTS가 윈도우(WSL2 또는 네이티브)에서 설치·학습되는지
- 두 엔진의 한국어 발음 품질 (맥에서 소리는 나옴, 사람이 들어 보고 판단)
- ONNX 변환이 되는지
- 윈도우에서 gui.py, system 엔진(PowerShell 음성), MeloTTS 실행
- 윈도우 GPU 실행이 CPU보다 느린 이유
- 학습 서버(도커)가 리눅스 + NVIDIA에서 도는지 (nginx 입구, VPN/Cloudflare Access 포함)
- (확인됨) 맥 CPU 실행 속도: 긴 문장 기준 GPT-SoVITS RTF 0.27, MeloTTS RTF 0.22
- (확인됨, 2026-12-09) GPT-SoVITS 학습이 RTX 5070 Laptop + torch 2.11.0+cu128에서 끝까지 됨. GPT 단계는 `gptsovits_s1_single.py`로 감싸서 돈다 (위 "윈도우" 절)
- (확인됨, 2026-12-09) 실행 앱 speak.py가 윈도우에서 GPT-SoVITS 모델로 읽기·재생·저장됨

위 내용은 2026-12-08 각 저장소 README 기준이다. 버전이 바뀌면 다시 확인한다.

## 지키는 것

- 라이선스는 쓰기 전에 직접 읽는다 (두 엔진 모두 MIT로 표시되어 있지만 사전 학습 모델은 따로일 수 있다).
- 녹음 품질이 결과를 가장 크게 좌우한다. 잡음·울림·배경음 없이 한 사람만.
