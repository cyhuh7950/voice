"""
whisper (stt) 서버 — faster-whisper large-v3, GPU(CUDA).

HTTP 규격은 _common/voiceapi.py 가 처리한다. 여기서는 모델 로딩과 추론만 구현한다.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_here = Path(__file__).resolve().parent
sys.path[:0] = [str(_here), str(_here.parent / "_common")]

import numpy as np  # noqa: E402

from voiceapi import STT_SAMPLE_RATE, EngineSpec, create_app, run  # noqa: E402

MODEL = os.getenv("MODEL_NAME", "large-v3")
DEVICE = os.getenv("DEVICE", "cuda")
COMPUTE_TYPE = os.getenv("COMPUTE_TYPE", "float16")
BEAM_SIZE = int(os.getenv("BEAM_SIZE", "5"))

_model = None


def load() -> None:
    global _model
    from faster_whisper import WhisperModel

    _model = WhisperModel(
        MODEL,
        device=DEVICE,
        compute_type=COMPUTE_TYPE,
        download_root="/models",
    )


def transcribe(
    audio: np.ndarray,
    *,
    language: str | None,
    prompt: str | None,
    temperature: float,
    task: str,
) -> dict:
    """audio 는 16kHz mono float32 (-1.0~1.0)."""
    segments_iter, info = _model.transcribe(
        audio,
        language=language,
        initial_prompt=prompt,
        temperature=temperature,
        task=task,
        beam_size=BEAM_SIZE,
        vad_filter=True,
    )
    segments = []
    text_parts = []
    for seg in segments_iter:
        text_parts.append(seg.text)
        segments.append({
            "id": seg.id,
            "start": round(seg.start, 3),
            "end": round(seg.end, 3),
            "text": seg.text,
        })
    return {
        "text": "".join(text_parts).strip(),
        "language": language or info.language,
        "segments": segments,
    }


spec = EngineSpec(
    name="whisper-komix-v2",
    kind="stt",
    model=MODEL,
    port=int(os.getenv("PORT", "8108")),
    languages=[],  # faster-whisper 는 99개 언어 자동 감지
    sample_rate=STT_SAMPLE_RATE,
    extra={
        "backend": "faster-whisper",
        "device": DEVICE,
        "compute_type": COMPUTE_TYPE,
        "supports_translate": True,
        "license": "KoMix v2 모델 배포 조건 참조",
    },
)

app = create_app(spec, loader=load, transcribe=transcribe)

if __name__ == "__main__":
    run(app, spec)
