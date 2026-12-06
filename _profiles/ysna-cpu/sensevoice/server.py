from __future__ import annotations

import os
import sys
from pathlib import Path

_here = Path(__file__).resolve().parent
sys.path[:0] = [str(_here), str(_here.parent / "_common")]

import numpy as np
from voiceapi import STT_SAMPLE_RATE, EngineSpec, create_app, run
from streaming import install_generic_stream

MODEL = os.getenv("MODEL_NAME", "iic/SenseVoiceSmall")
DEVICE = os.getenv("DEVICE", "cpu")
LANGUAGE = os.getenv("LANGUAGE", "ko")
USE_ITN = os.getenv("USE_ITN", "1") == "1"
_model = None


def load() -> None:
    global _model
    from funasr import AutoModel
    _model = AutoModel(model=MODEL, device=DEVICE, disable_update=True, disable_pbar=True)


def transcribe(audio: np.ndarray, *, language: str | None, prompt: str | None,
               temperature: float, task: str) -> dict:
    result = _model.generate(
        input=audio,
        cache={},
        language=language or LANGUAGE,
        use_itn=USE_ITN,
        batch_size_s=60,
    )
    item = result[0] if result else {}
    text = item.get("text", item.get("sentence", ""))
    # 2026-12-02 보완: SenseVoice는 언어·감정·소리 태그(<|ko|><|NEUTRAL|>…)를 붙여 돌려준다 — FunASR 공식 후처리로 글만 남긴다
    from funasr.utils.postprocess_utils import rich_transcription_postprocess
    text = rich_transcription_postprocess(text)
    return {"text": text.strip(), "language": language or LANGUAGE, "segments": []}


spec = EngineSpec(
    name="sensevoice",
    kind="stt",
    model=MODEL,
    port=int(os.getenv("PORT", "8106")),
    languages=["ko", "en", "ja", "zh", "yue"],
    sample_rate=STT_SAMPLE_RATE,
    extra={
        "backend": "FunASR SenseVoiceSmall",
        "device": DEVICE,
        "supports_translate": False,
        "license": "FunASR MIT / model terms from upstream",
    },
)

app = create_app(spec, loader=load, transcribe=transcribe, routes=install_generic_stream)

if __name__ == "__main__":
    run(app, spec)
