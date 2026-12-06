# moss-tts-nano tts — linux/arm64 CPU (ONNX Runtime)
#
# 빌드 컨텍스트는 상위 폴더다 (_common/voiceapi.py 를 함께 넣기 때문):
#   docker build -f moss-tts-nano/Dockerfile ..
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models \
    PORT=8207

# ffmpeg 는 오디오 디코딩/인코딩에 필수다. curl 은 헬스체크용.
# libsndfile1 은 soundfile 이 dlopen 한다 (참조 음성 읽기에 쓴다).
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg curl libsndfile1 \
 && rm -rf /var/lib/apt/lists/*

# 호스트의 폴더별 venv 와 같은 격리를 이미지 안에서도 유지한다.
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /app
COPY moss-tts-nano/requirements.txt ./requirements.txt
RUN pip install --upgrade pip wheel setuptools \
 && pip install -r requirements.txt

COPY _common/voiceapi.py ./voiceapi.py
COPY moss-tts-nano/server.py ./server.py
# 참조 음성. 내장 프리셋에 한국어 음색이 없어 한국어는 이쪽이 품질이 낫다.
COPY moss-tts-nano/voices/ ./voices/
# 업스트림이 라이브러리 API 를 문서화하지 않아 저장소를 통째로 쓴다.
# onnx_tts_runtime.py 는 패키지 안이 아니라 저장소 최상위에 있는 모듈이다.
COPY moss-tts-nano/repo/ ./repo/

RUN mkdir -p /models
# onnx_tts_runtime 은 자기 저장소 밑의 models/ 를 기본 경로로 보고, 그 경우에만 ONNX 자산을
# 자동으로 받는다. 그 자리를 /models 볼륨으로 연결해 받은 모델이 컨테이너 밖에 남게 한다.
RUN rm -rf /app/repo/models && ln -s /models /app/repo/models
VOLUME ["/models"]

EXPOSE 8207
HEALTHCHECK --interval=30s --timeout=5s --start-period=900s --retries=5 \
  CMD curl -fsS "http://localhost:${PORT}/health" || exit 1

CMD ["python", "-u", "server.py"]
