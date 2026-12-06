from __future__ import annotations

import os
import sys
from pathlib import Path

_here = Path(__file__).resolve().parent
sys.path[:0] = [str(_here), str(_here.parent / "_common")]

import numpy as np
from voiceapi import STT_SAMPLE_RATE, EngineSpec, create_app, run

MODEL = os.getenv("MODEL_NAME", "iic/speech_campplus_sv_zh-cn_16k-common")
DEVICE = os.getenv("DEVICE", "cpu")
_model = None


def load() -> None:
    global _model
    from funasr import AutoModel
    _model = AutoModel(model=MODEL, device=DEVICE, disable_update=True, disable_pbar=True)


def embed(audio: np.ndarray) -> np.ndarray:
    result = _model.generate(input=audio, embedding=True)
    vector = result[0]["spk_embedding"]
    if hasattr(vector, "detach"):
        vector = vector.detach().cpu().numpy()
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm else vector


spec = EngineSpec(
    name="cam-plus",
    kind="speaker",
    model=MODEL,
    port=int(os.getenv("PORT", "8108")),
    languages=[],
    sample_rate=STT_SAMPLE_RATE,
    extra={
        "backend": "FunASR CAM++ / 3D-Speaker",
        "device": DEVICE,
        "similarity": "cosine (dot product of normalized vectors)",
        "license": "Apache-2.0 / model terms from upstream",
    },
)

app = create_app(spec, loader=load, embed=embed)

if __name__ == "__main__":
    run(app, spec)
