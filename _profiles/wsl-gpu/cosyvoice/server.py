"""
cosyvoice (tts) 서버 — Fun-CosyVoice3-0.5B, GPU(CUDA).

CosyVoice3는 SFT 프리셋 보이스가 없고 zero-shot 음성 복제만 지원한다.
그래서 "voice" 는 보이스 이름이 아니라 voices/<voice>.wav(+ .txt) 참조 프롬프트를 가리킨다.

HTTP 규격은 _common/voiceapi.py 가 처리한다. 여기서는 모델 로딩과 합성만 구현한다.
"""

from __future__ import annotations

import os
import site
import sys
from pathlib import Path


def _ensure_cuda_libs_on_ld_path() -> None:
    """onnxruntime-gpu 는 torch 와 달리 pip 로 받은 nvidia-*-cu12 안의 .so 를
    스스로 찾지 못한다 (dlopen 이 LD_LIBRARY_PATH 를 본다). dlopen 은 프로세스 시작 시점의
    값만 보므로, 여기서 os.environ 을 고쳐도 이미 로드된 프로세스에는 소용없다.
    빠졌으면 값을 채운 뒤 self-exec 로 다시 시작한다 (한 번만 — 채워지면 재귀하지 않는다)."""
    lib_dirs = []
    for site_dir in site.getsitepackages():
        nvidia_dir = Path(site_dir) / "nvidia"
        if nvidia_dir.is_dir():
            lib_dirs += [str(p) for p in sorted(nvidia_dir.glob("*/lib")) if p.is_dir()]
    if not lib_dirs:
        return
    current = os.environ.get("LD_LIBRARY_PATH", "")
    if all(d in current.split(":") for d in lib_dirs):
        return
    os.environ["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([current] if current else []))
    os.execv(sys.executable, [sys.executable] + sys.argv)


_ensure_cuda_libs_on_ld_path()

_here = Path(__file__).resolve().parent
sys.path[:0] = [
    str(_here),
    str(_here.parent / "_common"),
    str(_here / "repo"),
    str(_here / "repo" / "third_party" / "Matcha-TTS"),
]

import numpy as np  # noqa: E402

from voiceapi import EngineSpec, create_app, run  # noqa: E402

MODEL_DIR = os.getenv("MODEL_NAME", "/models/Fun-CosyVoice3-0.5B")
VOICES_DIR = _here / "voices"
DEFAULT_VOICE = os.getenv("DEFAULT_VOICE", "default")

_cosyvoice = None
_voice_cache: dict[str, tuple[str, str]] = {}


def load() -> None:
    global _cosyvoice
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('CosyVoice CUDA requires a visible NVIDIA GPU')

    from cosyvoice.cli.cosyvoice import AutoModel

    _cosyvoice = AutoModel(model_dir=MODEL_DIR, fp16=True)


def _voice(voice_id: str | None) -> tuple[str, str]:
    """voice_id -> (prompt_wav_path, prompt_text). 캐시로 파일 IO 를 줄인다."""
    vid = voice_id or DEFAULT_VOICE
    cached = _voice_cache.get(vid)
    if cached:
        return cached
    wav_path = VOICES_DIR / f"{vid}.wav"
    txt_path = VOICES_DIR / f"{vid}.txt"
    if not wav_path.is_file() or not txt_path.is_file():
        raise ValueError(f"알 수 없는 voice: {vid} (voices/{vid}.wav + .txt 필요)")
    prompt_text = txt_path.read_text(encoding="utf-8").strip()
    result = (str(wav_path), prompt_text)
    _voice_cache[vid] = result
    return result


_LANG_TAGS = {"ko", "en", "zh", "ja", "yue"}


def synthesize(
    text: str,
    *,
    voice: str | None,
    language: str | None,
    speed: float,
) -> tuple[np.ndarray, int]:
    prompt_wav, prompt_text = _voice(voice)

    tag = language if language in _LANG_TAGS else None
    if tag:
        # 참조 음성과 다른 언어로 말하게 할 때만 cross-lingual 경로를 쓴다.
        gen = _cosyvoice.inference_cross_lingual(
            f"<|{tag}|>{text}", prompt_wav, stream=False, speed=speed,
        )
    else:
        gen = _cosyvoice.inference_zero_shot(
            text, prompt_text, prompt_wav, stream=False, speed=speed,
        )
    out = next(iter(gen))["tts_speech"]  # torch.FloatTensor [1, N], -1.0~1.0
    wav = out.squeeze(0).cpu().numpy().astype(np.float32)
    return wav, _cosyvoice.sample_rate


def voices() -> list[dict]:
    result = []
    for wav_path in sorted(VOICES_DIR.glob("*.wav")):
        vid = wav_path.stem
        if (VOICES_DIR / f"{vid}.txt").is_file():
            result.append({"id": vid, "name": vid, "language": "-", "gender": "unknown"})
    return result


spec = EngineSpec(
    name="cosyvoice",
    kind="tts",
    model="Fun-CosyVoice3-0.5B",
    port=int(os.getenv("PORT", "8203")),
    languages=["zh", "en", "ja", "yue", "ko"],
    sample_rate=24000,  # AutoModel 로딩 후 cosyvoice.sample_rate 로 실제 값 확인
    extra={
        "backend": "CosyVoice3 (FunAudioLLM/CosyVoice)",
        "voice_mode": "zero-shot (3초 참조 음성 복제, voices/<id>.wav+.txt)",
        "supports_translate": False,
        "license": "Apache-2.0 (코드) — 모델 라이선스는 저장소 확인",
    },
)

app = create_app(spec, loader=load, synthesize=synthesize, voices=voices)

if __name__ == "__main__":
    run(app, spec)
