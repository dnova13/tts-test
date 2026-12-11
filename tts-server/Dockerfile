# TTS 학습 서버 이미지. api와 worker가 같은 이미지를 쓰고 실행 명령만 다르다.
# 빌드는 저장소 루트에서: docker compose -f tts-server/compose.yaml build
#
# GPU 서버: TORCH_INDEX=cu128 (기본). RTX 5070(sm_120)은 CUDA 12.8 이상이 필요하다.
#           CUDA 라이브러리는 PyTorch 패키지 안에 들어 있다. 서버에는 NVIDIA 드라이버만 있으면 된다.
# 맥 시험:  TORCH_INDEX=cpu (compose.cpu.yaml)
FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# ffmpeg: 녹음 변환, torchcodec / 빌드 도구: 일부 패키지(pyopenjtalk, jieba_fast 등)가 소스 빌드
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg git build-essential cmake libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# 1) PyTorch를 먼저 원하는 판(cu128 / cpu)으로 설치. 뒤의 요구 목록이 다른 판으로 바꾸지 않게
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128
RUN pip install torch torchaudio torchcodec --index-url ${TORCH_INDEX}

# 2) GPT-SoVITS 엔진 (맥에서 시험한 커밋으로 고정)
ARG GSV_REPO=https://github.com/RVC-Boss/GPT-SoVITS.git
ARG GSV_COMMIT=6d51ffceafbf240145619af4c92408a6e54b7924
RUN git clone ${GSV_REPO} /opt/GPT-SoVITS \
    && git -C /opt/GPT-SoVITS checkout ${GSV_COMMIT} \
    && rm -rf /opt/GPT-SoVITS/.git
WORKDIR /opt/GPT-SoVITS
# '--no-binary=opencc' 소스 빌드는 실패가 잦아 뺀다. resampy는 목록에 없는데 필요했다 (CLAUDE.md)
RUN grep -v -- '--no-binary' requirements.txt > /tmp/req.txt \
    && pip install -r /tmp/req.txt -r extra-req.txt resampy \
    && rm /tmp/req.txt

# 3) NLTK 데이터 (영어 처리용, 작음). 공식 install.sh와 같은 곳에서 받는다
ARG NLTK_URL=https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/nltk_data.zip
RUN python -c "import sys,urllib.request,zipfile,io; zipfile.ZipFile(io.BytesIO(urllib.request.urlopen('${NLTK_URL}').read())).extractall(sys.prefix)"

# 3-1) 일본어 발음 사전 (OpenJTalk, 약 100MB). 없으면 pyopenjtalk가 처음 쓸 때 패키지 폴더에 받으려 하는데,
#      컨테이너는 root가 아니라 쓰기 권한이 없어 일본어 학습·읽기가 실패한다. 공식 install.sh와 같은 곳에서 받는다
ARG OPENJTALK_URL=https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/open_jtalk_dic_utf_8-1.11.tar.gz
RUN python -c "import os,io,tarfile,urllib.request,pyopenjtalk; d=os.path.dirname(pyopenjtalk.__file__); tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen('${OPENJTALK_URL}').read())).extractall(d, filter='data')" \
    && python -c "import pyopenjtalk; print(pyopenjtalk.g2p('こんにちは'))"

# 4) 서버 패키지와 우리 코드
COPY tts-server/requirements.txt /tmp/server-req.txt
RUN pip install -r /tmp/server-req.txt && rm /tmp/server-req.txt
COPY tts-train  /app/tts-train
COPY tts-speak/engines  /app/tts-speak/engines
COPY tts-speak/audio.py /app/tts-speak/audio.py
COPY tts-server /app/tts-server

# 사전 학습 모델(약 5GB)은 이미지에 넣지 않는다. 실행할 때 이 두 곳에 붙인다 (compose.yaml)
#   /opt/GPT-SoVITS/GPT_SoVITS/pretrained_models
#   /opt/GPT-SoVITS/GPT_SoVITS/text/G2PWModel
ENV TTS_GPTSOVITS_REPO=/opt/GPT-SoVITS \
    TTS_TRAIN_PYTHON=/usr/local/bin/python \
    TTS_HOME=/data

# root로 돌리지 않는다. 서버의 데이터 폴더 소유자와 UID를 맞춘다 (기본 1000)
ARG UID=1000
# GPT-SoVITS는 작업 폴더(엔진 루트)에 임시 파일을 쓴다 → 엔진 폴더도 tts 소유로
RUN useradd --uid ${UID} --create-home tts && mkdir -p /data && chown tts /data \
    && chown -R tts /opt/GPT-SoVITS
USER tts
WORKDIR /app/tts-server
EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
