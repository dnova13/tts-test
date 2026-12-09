# 윈도우(RTX 5070)로 이어서 하기

맥(M4 Pro)에서 만들고 시험한 것을 윈도우에서 설치·학습·실행해 보는 인수인계 문서다.
먼저 README.md, CLAUDE.md, tts-train/README.md, tts-speak/README.md를 읽는다.

## 목표

- `D:\Workspace\2026-code\tts-test`에 클론
- 윈도우에서 GPT-SoVITS 설치 → nishow 녹음으로 학습 → 실행 앱으로 소리 확인
- 알게 된 것은 CLAUDE.md에 적는다 (커밋은 사용자가 시킬 때만)

## 깃에 없는 것 (따로 옮김)

- `tts-train/data/nishow/wavs/nishow.wav` — 맥에서 USB 등으로 옮긴다
- `tts-train/data/nishow/metadata.csv` — 없으면 아래 한 줄로 만든다 (UTF-8)

  ```
  nishow.wav|오늘 그, 그거 한다고 해도, 그건 뇌절은 내가 알아서 커트할 거니까 걱정하지 마세요. 나는 내 얘기가 더 중요해.
  ```

- 엔진 코드·사전 학습 모델(`tts-train/engines/`), 가중치(`.pth`, `.ckpt`), 참고 음성(`ref.wav`)
  - `models/nishow_trained`는 가중치가 없어서 윈도우에서 동작하지 않는다
  - `my_voice`, `nishow`, `nishow_clean`도 `ref.wav`가 없어서 동작하지 않는다

## 순서

1. 클론

   ```
   cd D:\Workspace\2026-code
   git clone https://github.com/dnova13/tts-test
   ```

2. 환경 확인, 엔진 받기

   ```
   cd tts-test\tts-train
   python check_env.py
   python setup_engines.py
   ```

3. GPT-SoVITS 설치

   ```
   cd engines\GPT-SoVITS
   pwsh -F install.ps1 --Device CU128 --Source HF
   ```

   - RTX 5070은 CUDA 12.8 이상용 PyTorch가 필요하다 (`CU128`)
   - ffmpeg.exe·ffprobe.exe, VS 재배포 패키지가 필요하다 (공식 README)
   - 그 환경의 python으로 `check_env.py`를 돌려 device가 `cuda`인지 확인

4. 녹음 정리

   ```
   python prepare_data.py --voice nishow --engine gptsovits
   ```

5. 학습 (GPT-SoVITS 환경의 python으로)

   ```
   python train_gptsovits.py --voice nishow --export-name nishow_win
   ```

   - 이미 있는 `model.json`은 덮어쓰지 않으므로 `--export-name`으로 새 이름을 준다
   - GPU 메모리 12GB라 batch는 기본 4. 2060(6GB)이면 `--batch 2`
   - 걸린 시간, GPU 메모리 사용량을 적어 둔다

6. 실행 앱

   ```
   cd ..\tts-speak
   pip install -r requirements.txt      (GPT-SoVITS 환경에 더해도 됨)
   python speak.py nishow_win --save out
   python gui.py nishow_win
   ```

7. 결과를 CLAUDE.md에 적는다: 설치 함정, 학습 시간, 실행 RTF

## 맥에서 겪은 함정 (윈도우에서도 나올 수 있음)

- GPT-SoVITS 요구 목록의 `--no-binary=opencc` 소스 빌드 실패 → wheel로 설치 (cmake도 pip로)
- 요구 목록에 없는데 필요했던 것: `resampy`
- torchcodec은 시스템 ffmpeg(공유 라이브러리)가 있어야 한다
- 학습 가중치 폴더(`SoVITS_weights_v2`, `GPT_weights_v2`)는 WebUI가 만든다 → 스크립트가 미리 만들게 해 둠
- 같은 이름으로 다시 학습할 때 `engines/GPT-SoVITS/logs/<이름>/logs_s2_v2`, `logs_s1_v2`가 남아 있으면
  이어서 하려다 건너뛰거나, GPT는 PosixPath 때문에 불러오기 실패 → 그 폴더를 옆으로 옮긴다
- 6초 녹음 1개로 학습하면 과적합 (문장이 14초로 늘어남). 이번엔 "GPU로 끝까지 도는지" 확인용이다.
  품질을 보려면 녹음 1분 이상
- MeloTTS는 이번 범위가 아니다 (윈도우 학습은 WSL2에서 먼저, mecab 대소문자 충돌 있음)

## 맥 결과 (2026-12-08, 비교용)

| 항목 | 결과 |
|---|---|
| GPT-SoVITS 실행 (CPU) | RTF 약 0.27 |
| MeloTTS 실행 (CPU) | RTF 약 0.22, 첫 실행 47초 (모델 받기) |
| GPT-SoVITS 학습 (CPU, 6초 1개) | SoVITS 8회 + GPT 15회, 몇 분 |
| GUI | 불러오기·읽기·저장 확인 |

## 아직 확인 안 된 것

- RTX 5070 + 최신 PyTorch에서 GPT-SoVITS 학습
- 실행 앱이 윈도우에서 도는지 (system 엔진의 PowerShell 음성, sounddevice 재생, PySide6)
