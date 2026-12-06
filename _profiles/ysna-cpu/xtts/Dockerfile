# xtts CPU image
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models \
    PORT=8204 \
    COQUI_TOS_AGREED=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential ffmpeg libsndfile1 curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY xtts/requirements.txt ./requirements.txt
RUN pip install --upgrade pip wheel setuptools \
 && pip install -r requirements.txt

COPY _common/voiceapi.py ./voiceapi.py
COPY xtts/server.py ./server.py
COPY xtts/voices/ ./voices/

RUN mkdir -p /models
VOLUME ["/models"]

EXPOSE 8204
HEALTHCHECK --interval=30s --timeout=5s --start-period=900s --retries=5 \
  CMD curl -fsS "http://localhost:${PORT}/health" || exit 1

CMD ["python", "-u", "server.py"]
