# tts-server — 학습 서버

녹음을 올리면 목소리 모델을 학습해서 zip으로 내준다. 학습은 오래 걸려서 뒤에서 하고, 화면을 닫아도 계속된다.
받기 전에 웹 화면에서 아무 문장이나 읽혀 **들어볼 수 있다** (들어보기).
모델을 받은 앱(`tts-speak`)은 자기 컴퓨터에서 오프라인으로 읽는다. 설계 배경은 [README 7장](../README.md#7-서버-구조-계획).

```
[웹 화면] → [api.py] → [작업 목록 jobs.db] ← [worker.py] → tts-train (prepare_data → train_gptsovits) → model.zip
                 └─ 들어보기 → [preview.py] → model.zip을 풀어 tts-speak 엔진으로 읽기 → wav
```

## 파일

| 파일 | 하는 일 |
|---|---|
| `api.py` | FastAPI. 업로드·검사·작업 등록·상태·기록·다운로드·취소. 바로 응답한다 |
| `worker.py` | 대기 작업을 먼저 올라온 순서로 하나씩 학습한다. tts-train을 별도 프로세스로 실행 |
| `preview.py` | 들어보기. 완성 모델을 메모리에 하나 올려 두고 문장을 읽어 wav로 준다. api만 부른다 (밖에 안 염) |
| `db.py` | SQLite 작업 목록. 상태 `queued → running → done / failed / canceled (→ expired)` |
| `storage.py` | 작업 폴더, zip 안전하게 풀기, 파일+문장 저장, `prepare_data.py --check`로 검사 |
| `settings.py` | 설정 (전부 환경 변수) |
| `web/index.html` | 업로드·목록·받기 화면 (프레임워크 없이 HTML 한 장) |
| `Dockerfile` | api·worker 공용 이미지 (GPT-SoVITS + PyTorch cu128 + 서버 코드) |
| `compose.yaml` | api, worker(GPU), nginx(시험용 입구, `--profile nginx`) |
| `compose.cpu.yaml` | GPU 없는 곳(맥)에서 구조만 시험할 때 덧붙임 |
| `nginx/` | `tts.conf`(api로 넘김), `allow.conf.example`(허용 IP) |
| `.env.example` | 서버별 설정(폴더, 포트, 학습 횟수). `.env`로 복사해서 씀 |
| `fetch_pretrained.py` | 서버에 사전 학습 모델 받기 |
| `deploy.py` | 서버에서 `git pull` → 확인 → 빌드 → 시작 → 동작 확인 |

## 설정 (환경 변수)

| 이름 | 기본 | 설명 |
|---|---|---|
| `TTS_HOME` | `tts-server/var` | 작업 목록·업로드·모델. 리눅스 서버는 `/srv/tts` 권장 |
| `TTS_TRAIN_PYTHON` | 지금 Python | GPT-SoVITS가 설치된 Python |
| `TTS_MAX_UPLOAD_MB` | 500 | 업로드 한 번 최대 크기 (Cloudflare 무료는 100MB까지 통과) |
| `TTS_MIN_TOTAL_SEC` | 5 | 녹음 합계가 이보다 적으면 거절. 품질을 바라면 60 이상 |
| `TTS_SOVITS_EPOCHS` / `TTS_GPT_EPOCHS` | 8 / 15 | 학습 횟수 |
| `TTS_BATCH` | 4 | GPU 6GB(2060)면 2 |
| `TTS_KEEP_WORK` | 0 | 1이면 완료 뒤에도 원본·중간물을 남김 (디버깅) |
| `TTS_MODEL_KEEP_DAYS` | 30 | 완성 모델 보관 일수. 지나면 zip을 지우고 "만료" |
| `TTS_ALLOW_CPU` | 0 | 1이면 GPU 없이도 워커가 시작한다 (맥 시험용). 기본은 GPU가 안 보이면 바로 멈춘다 |
| `TTS_PREVIEW_URL` | `http://127.0.0.1:8100` | api가 부를 들어보기 주소 (도커는 `http://preview:8100`) |
| `TTS_PREVIEW_DEVICE` | `cpu` | 들어보기 장치. 학습 GPU와 메모리가 부딪히지 않게 기본은 CPU. 넉넉하면 `cuda` |
| `TTS_PREVIEW_MAX_CHARS` | 200 | 들어보기 문장 최대 글자 수 |

## 실행 (개발: 맥·윈도우)

```bash
cd tts-server
python -m venv .venv && .venv/bin/pip install -r requirements.txt
export TTS_TRAIN_PYTHON=$PWD/../tts-speak/.venv-gptsovits/bin/python
.venv/bin/uvicorn api:app --host 127.0.0.1 --port 8000     # 터미널 1
.venv/bin/python worker.py                                 # 터미널 2 (같은 환경 변수)
$TTS_TRAIN_PYTHON -m uvicorn preview:app --host 127.0.0.1 --port 8100   # 터미널 3: 들어보기 (엔진 환경에서)
```

브라우저로 `http://127.0.0.1:8000` → 녹음 올리기.

## 올리는 형식

- **zip 하나**: `metadata.csv`(한 줄에 `파일이름|문장`) + `wavs/` 아래 소리 파일. 맨 위 폴더 하나로 싸여 있어도 된다.
- **파일 + 문장**: 소리 파일 여러 개와 파일마다 문장. 서버가 zip과 같은 모양으로 저장한다.
- 올리는 순간 `prepare_data.py --check`로 검사하고, 문제가 있으면 바로 거절한다 (학습 때와 같은 기준).
- **긴 녹음 (15초 초과, 하나에 20분까지)**: 학습 전에 스크립트에 맞춰 자동으로 나눈다 (`tts-train/split_long.py`).
  GPT-SoVITS는 녹음 하나가 54초(SoVITS는 약 38초)를 넘으면 학습에서 빼기 때문이다. 공식 WebUI도 학습 전에 자른다.
  - 강제 정렬로 스크립트 단어마다 시각을 찾고, 쉬는 곳에서 3~12초 조각으로 자른다. 조각 문장은 스크립트 원문.
  - 조각마다 받아쓰기(faster-whisper)로 대조해서, 스크립트와 실제 말이 다른 조각은 뺀다 (작업 목록에 "주의"로 표시).
  - 문장 앞에 시각을 적으면 더 정확하다: `[00:05] 문장`, `[00:05 ~ 00:10] 문장`, `[01:02:03] 문장` (hh:mm:ss 또는 mm:ss).
    시각은 대략값이면 된다 (앞뒤 3초 여유). 시각 없이 이어지는 줄은 앞 시각 구간에 붙는다. `( )` 안은 메모로 뺀다.
  - 처음 한 번 모델을 받는다: 정렬 약 1.2GB, 받아쓰기 약 1.6GB (`/data/cache`에 남아 다음부터는 바로).
  - 맥 도커 CPU 시험 (동생쇼 60초, 2026-12-11): 정렬 2.5초, 받아쓰기 포함 약 1분. 7조각 중 5개 사용,
    스크립트에 없는 말("이게 막 돼있고")이 있는 2조각은 뺌. 시각을 적은 스크립트도 같은 결과 (경계는 적은 줄과 일치).
- **녹음 언어**: 한국어(`ko`) / 일본어(`ja`) / 영어(`en`) 중 하나를 고른다. 한 작업은 한 언어로만 학습한다 (녹음과 문장 모두 그 언어).
  섞인 언어 자동 판별(`auto`)은 쓰지 않는다 (한자만 있는 일본어를 중국어로 잘못 봄).
- 들어보기에서는 **읽을 언어**를 따로 고를 수 있다. 일본어로 학습한 목소리로 한국어를 읽는 식 (GPT-SoVITS 교차 언어 기능).
  목소리는 같고, 학습하지 않은 언어는 억양·발음이 덜 자연스럽다.

## API

| 요청 | 하는 일 |
|---|---|
| `GET /languages` | 고를 수 있는 언어 (화면 순서: 한국어, 일본어, 영어) |
| `POST /jobs` | `archive`(zip) 또는 `files`+`texts`(같은 순서), `name`, `language`(ko/ja/en, 기본 ko) → 검사 → 작업 등록 |
| `GET /jobs` | 목록 (상태, 대기 순번 `ahead`, 단계 `detail`, 진행률 `percent`(추정), 남은 시간 `eta_sec`(20% 넘어서부터), 실패 이유) |
| `GET /jobs/{id}` | 작업 하나 |
| `GET /jobs/{id}/log` | 학습 기록 끝부분 |
| `GET /jobs/{id}/model` | 완성 모델 zip |
| `POST /jobs/{id}/speak` | 들어보기. JSON `{"text": "문장", "lang": "ko"}` (`lang`을 빼면 학습한 언어) → wav (헤더 `X-Audio-Seconds`, `X-Took-Seconds`). 처음 한 번은 모델 불러오기로 10~30초 |
| `DELETE /jobs/{id}` | 대기 → 취소, 학습 중 → 멈춤 요청, 끝난 작업 → 파일과 기록 삭제 |

## 작업 폴더

```
$TTS_HOME/
  jobs.db
  jobs/<작업ID>/
    upload/     올린 원본 (완료 뒤 지움)
    work/       정리한 데이터, 학습 중간물·가중치, 모델 폴더 (완료 뒤 지움, 실패하면 원인 보려고 남김)
    train.log   학습 기록
    model.zip   완성 모델: model.json(engine_repo 없음) + 가중치 + ref.wav
    preview/    들어보기용으로 푼 모델 (만료·삭제 때 같이 지움)
```

## 모델 받기 (앱 쪽)

```bash
cd tts-speak
export CF_ACCESS_CLIENT_ID=... CF_ACCESS_CLIENT_SECRET=...   # Access로 막은 경우만. VPN이면 필요 없음
python fetch_model.py --server https://tts.example.com --list
python fetch_model.py --server https://tts.example.com --job <작업ID> --name myvoice
python fetch_model.py --zip 받은파일.zip --name myvoice    # 웹 화면에서 받은 zip
python gui.py myvoice
```

## 리눅스 서버에 올리기 (도커)

```
[밖] ──(시험) nginx :8080, IP 제한──┐
     ──(나중) VPN / Access ─────────┤
                                    ▼
                       api :8000 (127.0.0.1만) ── /srv/tts/data ── worker (GPU, 학습)
                          └──────────────────────── preview (CPU, 들어보기)
                                       worker·preview 공통: /srv/tts/models (사전 학습 모델)
```

### 1. 서버 준비 (처음 한 번, `sudo` 필요)

1. NVIDIA 드라이버: `sudo ubuntu-drivers install` → 재부팅 → `nvidia-smi`. RTX 5070은 570 이상.
2. Docker Engine 설치 (공식 문서), 내 계정을 `docker` 그룹에 넣기.
3. NVIDIA Container Toolkit 설치 → `sudo nvidia-ctk runtime configure --runtime=docker` → `sudo systemctl restart docker`.
4. 확인: `docker run --rm --gpus all ubuntu nvidia-smi` 에서 GPU가 보이면 된다.
5. 폴더: `sudo mkdir -p /srv/tts/data /srv/tts/models && sudo chown -R $(id -u):$(id -g) /srv/tts`

CUDA Toolkit은 서버에 깔지 않는다. CUDA 라이브러리는 이미지 안 PyTorch에 들어 있고, 서버 드라이버만 빌려 쓴다.

### 2. 코드와 모델 (일반 계정)

```bash
git clone https://github.com/dnova13/tts-test ~/tts-test && cd ~/tts-test
python3 tts-server/fetch_pretrained.py                 # /srv/tts/models 에 약 5GB
cp tts-server/.env.example tts-server/.env             # 폴더·포트·학습 횟수. TTS_UID는 id -u 값
cp tts-server/nginx/allow.conf.example tts-server/nginx/allow.conf   # 내 IP 적기
```

### 3. 올리기

```bash
python3 tts-server/deploy.py --nginx     # git pull → 확인 → 빌드 → 시작 → api 응답 확인
```

- 브라우저: `http://<서버 IP>:8080` (allow.conf에 적은 IP에서만)
- 기록: `docker compose -f tts-server/compose.yaml logs -f worker`
- 내리기: `python3 tts-server/deploy.py --down`
- 코드를 고친 뒤에는 같은 `deploy.py --nginx`를 다시 실행하면 된다. 학습 중이면 그 작업은 대기로 돌아가 다시 시작한다.
- 워커가 `GPU(CUDA)가 안 보입니다`로 멈추면 1-3, 1-4를 확인한다.
- 처음 빌드는 오래 걸린다 (PyTorch·GPT-SoVITS 설치, 이미지 약 10GB).

### nginx로 시험할 때 조심할 것

- **서버에 인증이 없다.** `allow.conf`에 적은 IP만 들어온다. `allow all`로 두면 주소를 아는 누구나 녹음을 올리고 모델을 받아 갈 수 있다.
- 공유기에서 8080을 열어야 밖에서 들어온다. 시험이 끝나면 닫고 VPN/Access로 바꾼다 (`deploy.py`를 `--nginx` 없이).
- http라서 오가는 녹음이 암호화되지 않는다. 시험 녹음만 쓴다.
- `allow.conf`를 고친 뒤에는 `docker compose -f tts-server/compose.yaml --profile nginx exec nginx nginx -s reload`로 다시 읽힌다 (맥 Docker Desktop은 파일 변경이 늦게 보일 수 있어 몇 초 뒤에 한다).
- 서버에 이미 nginx가 있으면 이 컨테이너 대신 그 nginx에 `nginx/tts.conf`의 `location` 부분을 넣고 `proxy_pass http://127.0.0.1:8000;`으로 바꾼다.

### 맥에서 구조만 시험 (GPU 없음)

```bash
python3 tts-server/deploy.py --cpu --no-pull --nginx   # .env 에 맥 경로를 적어 둔다
```

### 접근 막기 (VPN 또는 Cloudflare Access)

서버 자체에는 인증이 없다. 그래서 **API는 `127.0.0.1`에서만 받고**, 밖에서는 아래 둘 중 하나를 거쳐서만 들어온다. 공유기 포트를 열거나 `--host 0.0.0.0`으로 띄우지 않는다 (그러면 아무나 들어온다).

| 방식 | 설정 | 앱(`fetch_model.py`) |
|---|---|---|
| VPN (Tailscale) | 서버에서 `tailscale serve --bg 8000` → 내 tailnet 기기에서만 `https://<서버이름>.<tailnet>.ts.net` | VPN만 켜 두면 됨 |
| Cloudflare Access | Tunnel(`tts.<도메인>` → `http://127.0.0.1:8000`) + Access 정책(내 이메일 등) | Access 서비스 토큰을 `CF_ACCESS_CLIENT_ID`/`SECRET` 환경 변수로 |

- 지인에게 열 때: Tailscale은 서버 기기만 공유하고, Access는 정책에 그 사람 이메일을 추가한다.
- 워커를 멈추면(재부팅 포함) 학습 중인 작업도 멈추고, 다시 시작할 때 대기 맨 앞으로 돌아가 처음부터 한다 (3번까지).

## 아직 안 한 것

- 사용자 로그인 (지금은 인증 없이 VPN·Access로만 막음, 소유자 `me`). 공개할 때 `settings.OWNER` 자리를 로그인 사용자로 바꾼다.
- MeloTTS 학습 (지금은 GPT-SoVITS만)
- 학습 횟수 단위 진행률 (지금은 단계 단위)
- 리눅스·NVIDIA에서 실제로 돌려 보기 (맥 CPU에서만 확인)
