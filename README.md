# tts-test

내가 만든 목소리로 글을 읽게 하는 TTS 시험 프로젝트입니다.
목소리 모델을 직접 학습하고, 키보드로 글을 치면 그 목소리로 말하게 해서 감을 잡는 것이 목표입니다.

- 전부 무료 오픈소스, 학습이 끝나면 오프라인으로 동작
- 학습은 윈도우(NVIDIA GPU)에서, 실행은 맥·윈도우 어디서나
- AI 비서 앱(`ai-assistant-electron-vite`)에는 아직 붙이지 않는다

작업할 때 고려할 사항은 [CLAUDE.md](CLAUDE.md)에 있다. 윈도우로 옮겨 이어 하는 방법은 [docs/windows-handoff.md](docs/windows-handoff.md).

---

## 실행 방법

### 화면 앱 (GUI)

```bash
cd tts-speak
source .venv-gptsovits/bin/activate        # 윈도우: .venv-gptsovits\Scripts\activate
python gui.py nishow_trained               # 모델 이름 생략하면 창에서 고름
```

1. 상태가 "준비 완료"가 될 때까지 기다린다 (모델 불러오기 약 6초).
2. 가운데 칸에 글을 입력한다.
3. **읽기** 또는 ⌘+Enter(윈도우 Ctrl+Enter)로 읽는다. **Esc**는 멈춤.

### 터미널 앱

```bash
cd tts-speak
source .venv-gptsovits/bin/activate
python speak.py nishow_trained             # 글 입력 후 Enter, /q로 끝
python speak.py --list                     # 모델 목록
```

### 가상환경은 모델 엔진에 맞게

| 가상환경 | 모델 |
|---|---|
| `.venv-gptsovits` | `my_voice`, `nishow`, `nishow_clean`, `nishow_trained` (GPT-SoVITS) |
| `.venv-melo` | `melo_kr` (MeloTTS) |
| 필요 없음 | `system` (컴퓨터 내장 목소리, `python3 speak.py`) |

가상환경 만들기·엔진 설치는 [tts-speak/README.md](tts-speak/README.md).

### 학습

```bash
cd tts-train
python3 prepare_data.py --voice nishow --engine gptsovits
../tts-speak/.venv-gptsovits/bin/python train_gptsovits.py --voice nishow --batch 2
```

결과는 `tts-speak/models/nishow_trained/`로 나온다. 자세한 내용은 [tts-train/README.md](tts-train/README.md).

---

## 1. 전체 구조

프로젝트는 **학습 도구**와 **실행 앱** 두 개로 나뉜다. 둘을 잇는 것은 **모델 폴더 하나**뿐이다.

```
[학습 도구 tts-train]  (윈도우, GPU)
  녹음 + 문장 목록
     ↓ 정리 (엔진별 형식으로 바꾸기)
     ↓ 학습 (GPT-SoVITS 또는 MeloTTS 파인튜닝)
  모델 폴더  ──────── 복사 ────────→  [실행 앱 tts-speak]  (맥·윈도우, CPU)
                                        키보드 입력 → 소리 생성 → 재생
```

### 학습 도구 (tts-train)

녹음을 받아 목소리 모델을 만드는 쪽이다. GPU가 필요해서 윈도우 컴퓨터에서 돌린다.

1. 녹음 파일과 "어떤 파일이 어떤 문장인지" 적은 목록을 받는다.
2. 녹음을 엔진이 요구하는 형식(모노, 샘플레이트, 목록 형식)으로 바꾼다.
3. 고른 엔진(GPT-SoVITS / MeloTTS)으로 이미 만들어진 모델을 내 녹음으로 추가 학습한다.
4. 결과를 실행 앱이 읽을 수 있는 모델 폴더로 내보낸다.

### 실행 앱 (tts-speak)

모델 폴더를 불러 글을 소리로 바꾸는 쪽이다. GPU 없이 CPU로 돈다.

1. 모델 폴더를 불러온다. 폴더 안의 설명 파일을 보고 어떤 엔진인지 안다.
2. 터미널에서 글을 입력받는다.
3. 엔진으로 소리를 만들어 스피커로 재생한다.

```
> 안녕하세요, 오늘 날씨 좋네요   (Enter)
  ▶ 재생 중... (0.4초 만에 생성)
>
```

- 처음에는 터미널 프로그램으로 만든다. 화면(창)은 필요하면 나중에.
- 모델 폴더만 바꾸면 다른 목소리가 된다.

### 두 프로젝트의 약속: 모델 폴더

실행 앱은 모델 폴더 하나만 안다. 학습 도구는 항상 이 모양으로 내보낸다.

```
models/<목소리 이름>/
  model.json      엔진 이름(gptsovits / melo), 언어, 샘플레이트, 들어 있는 파일 이름
  (엔진의 모델 파일들)
  (GPT-SoVITS면 참고 음성 + 그 문장)
```

- 처음에는 PyTorch 모델 파일(`.pth`, `.ckpt`)을 그대로 쓴다. 두 엔진 모두 ONNX 내보내기가 공식 기능이 아니기 때문이다.
- 나중에 ONNX 변환이 되면 같은 폴더 약속 안에서 가벼운 방식으로 바꾼다.

---

## 2. 학습 모델

**PyTorch는 도구(프레임워크)이고, 학습하는 모델은 따로 고른다.** 처음부터 만들지 않고, 이미 학습된 모델을 받아 내 녹음으로 추가 학습(파인튜닝)한다.

이 프로젝트는 **GPT-SoVITS와 MeloTTS 둘 다** 고를 수 있게 만든다.

| | GPT-SoVITS | MeloTTS |
|---|---|---|
| 구조 | GPT + VITS | VITS 계열 |
| 한국어 | V2부터 지원 | 지원 (사전 학습 모델 있음) |
| 필요한 녹음 | 몇 분으로도 가능 | 더 많이 필요한 편 |
| 무게 | 중간~무거움 | 가벼움 |
| 라이선스 | MIT | MIT |
| 공식 지원 환경 | 윈도우(CUDA 12.6 / 12.8), 리눅스, 맥 | Ubuntu + Python 3.9에서만 시험. 윈도우·맥은 Docker 권장 |
| 학습 방법 | 자체 WebUI (윈도우용 실행 파일 있음) | `train.sh` (bash) |
| ONNX 내보내기 | 공식 문서에 없음 | 공식 기능 아님 |
| 실행 속도 | M4 CPU에서 RTF 0.526 (소리 1초에 약 0.5초) | CPU 실시간 가능 |

- **GPT-SoVITS**: 녹음이 적을 때나 캐릭터 목소리를 낼 때 쓴다. 윈도우 지원이 가장 확실하다.
- **MeloTTS**: 가볍게 돌리고 싶을 때 쓴다. 리눅스 중심이라 윈도우에서는 WSL2로 해야 할 가능성이 높다.

(2026-12-08 각 저장소 README 기준. 실제로 도는지는 1단계에서 직접 확인한다.)

---

## 3. 컴퓨터별 역할

| 컴퓨터 | GPU | 역할 |
|---|---|---|
| 윈도우 RTX 5070 (RAM 32GB) | NVIDIA, GPU 메모리 12GB | **학습 주력** |
| 서버 RTX 2060 | NVIDIA, GPU 메모리 6GB | 학습 예비 (한 번에 넣는 양을 줄여야 함) |
| 맥북 M4 Pro (메모리 24GB) | 맥 GPU | 코드 작성, 실행 앱 시험. 학습은 하지 않음 |

- 학습을 맥에서 하지 않는 이유: GPT-SoVITS 공식 문서가 "맥 GPU로 학습하면 품질이 크게 떨어져 당분간 CPU로 학습한다"고 한다. MeloTTS는 맥에서 Docker를 권하는데, Docker 안에서는 맥 GPU를 못 쓴다.
- 코드는 맥에서 짜고, 폴더째 윈도우로 옮겨 학습한다. 그래서 학습 도구도 맥·윈도우 둘 다 되게 만든다.

---

## 4. 폴더

```
tts-test/
  README.md          이 문서 (구조 설명)
  CLAUDE.md          작업할 때 고려할 사항
  tts-train/         학습 도구
    data/            원본 녹음 + 문장 목록
    engines/         받아 둔 학습 코드 (GPT-SoVITS, MeloTTS)
    output/          엔진별로 정리한 학습 데이터, 학습 결과, 내보낸 모델 폴더
  tts-speak/         실행 앱
    engines/         엔진별 실행 코드
    models/          쓸 모델 폴더들
```

---

## 5. 진행 순서

| 단계 | 하는 일 | 어디서 | 확인할 것 |
|---|---|---|---|
| 1. 환경 준비 | 설치 안내, GPU 확인 | 윈도우 (5070, 2060) | GPU가 잡히는지, 두 엔진이 설치되는지 |
| 2. 말하기 먼저 | 이미 만들어진 한국어 모델로 실행 앱 완성 | 맥·윈도우 | 입력하면 바로 소리 나는지, 속도 |
| 3. 녹음 | 문장 목록 만들기 → 녹음 → 정리 | 아무 컴퓨터 | 잡음, 문장과 녹음 짝 |
| 4. 학습 | 두 엔진 각각 파인튜닝 | 윈도우 5070 | 걸린 시간, 중간 결과 |
| 5. 바꿔 끼우기 | 실행 앱이 내 모델을 쓰게 함 | 맥·윈도우 | 내 목소리로 나오는지, 발음, 두 엔진 비교 |

2단계를 먼저 하는 이유: 녹음과 학습에 시간을 쓰기 전에 말하기 부분이 되는지 확인해 둔다. 그러면 학습이 끝났을 때 모델 폴더만 바꾸면 된다.

---

## 6. 사용하는 도구

| 구분 | 학습 도구 | 실행 앱 |
|---|---|---|
| 언어 | Python 3.10~3.12 | Python |
| 프레임워크 | PyTorch (CUDA 12.8 이상용) | PyTorch (CPU), 나중에 가능하면 onnxruntime |
| 오디오 | ffmpeg (형식·샘플레이트 맞추기) | `sounddevice` (재생) |
| 녹음 | Audacity (무료) | - |
| 학습 확인 | TensorBoard, 엔진 WebUI | - |
