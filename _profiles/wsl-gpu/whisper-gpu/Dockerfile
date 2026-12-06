# whisper-gpu stt — linux/x86_64 GPU (CUDA 12 + cuDNN 9, CTranslate2 4.x 요구사항)
#
# 빌드 컨텍스트는 상위 폴더다 (_common/voiceapi.py 를 함께 넣기 때문):
#   docker build -f whisper-gpu/Dockerfile ..
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models \
    PORT=8101

# ffmpeg 는 오디오 디코딩/인코딩에 필수다. curl 은 헬스체크용.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg curl python3 python3-venv \
 && rm -rf /var/lib/apt/lists/*

# 호스트의 폴더별 venv 와 같은 격리를 이미지 안에서도 유지한다.
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /app
COPY whisper-gpu/requirements.txt ./requirements.txt
RUN pip install --upgrade pip wheel setuptools \
 && pip install -r requirements.txt

COPY _common/voiceapi.py ./voiceapi.py
COPY whisper-gpu/server.py ./server.py

RUN mkdir -p /models
VOLUME ["/models"]

EXPOSE 8101
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=5 \
  CMD curl -fsS "http://localhost:${PORT}/health" || exit 1

CMD ["python", "-u", "server.py"]
