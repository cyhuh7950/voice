# cosyvoice tts — linux/x86_64 GPU (CUDA 12 + cuDNN 9, RTX 5070 / sm_120)
#
# 빌드 컨텍스트는 cosyvoice/ 폴더다:
#   docker build -f Dockerfile .
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models \
    PORT=8203

# ffmpeg 는 오디오 디코딩/인코딩에 필수다. curl 은 헬스체크용.
# cosyvoice(repo) 의존: soundfile/librosa → libsndfile1, git(submodule 포함 clone) 필요.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg curl python3 python3-venv python3-dev git libsndfile1 g++ \
 && rm -rf /var/lib/apt/lists/*

# 호스트의 폴더별 venv 와 같은 격리를 이미지 안에서도 유지한다.
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /app
COPY requirements.txt ./requirements.txt
RUN pip install --upgrade pip wheel setuptools \
 && pip install -r requirements.txt

COPY voiceapi.py ./voiceapi.py
COPY server.py ./server.py
COPY repo/ ./repo/

RUN mkdir -p /models
VOLUME ["/models"]

# 콜드 로딩 실측 약 1014초(17분, WSL 디스크 I/O로 9GB 체크포인트 읽기) — 여유를 두고 1500초.
EXPOSE 8203
HEALTHCHECK --interval=30s --timeout=5s --start-period=1500s --retries=5 \
  CMD curl -fsS "http://localhost:${PORT}/health" || exit 1

CMD ["python3", "-u", "server.py"]
