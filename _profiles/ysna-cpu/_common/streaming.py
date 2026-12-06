from __future__ import annotations

import asyncio
import json
import os

import numpy as np
from fastapi import WebSocket

from voiceapi import STT_SAMPLE_RATE, EngineContext

CHUNK_SECONDS = float(os.getenv("STREAM_CHUNK_SECONDS", "1.0"))
MAX_BUFFER_SECONDS = float(os.getenv("STREAM_MAX_BUFFER_SECONDS", "20.0"))


def _common_prefix(a: str, b: str) -> str:
    n = 0
    for ca, cb in zip(a, b):
        if ca != cb:
            break
        n += 1
    if n == len(a) == len(b):
        return a
    cut = a.rfind(" ", 0, n)
    return a[:cut] if cut > 0 else ""


def install_generic_stream(ctx: EngineContext) -> list[str]:
    app = ctx.app
    transcribe = ctx.handler("transcribe")

    @app.websocket("/v1/audio/stream")
    async def audio_stream(ws: WebSocket) -> None:
        await ws.accept()
        try:
            ctx.engine.require()
        except Exception as exc:
            await ws.send_json({"type": "error", "detail": str(exc)})
            await ws.close()
            return

        language = ws.query_params.get("language") or "ko"
        buffer = np.zeros(0, dtype=np.float32)
        pending = 0
        previous = ""
        confirmed = ""

        async def decode(final: bool) -> None:
            nonlocal previous, confirmed, buffer
            if buffer.size == 0:
                return
            result = await ctx.offload(
                lambda: transcribe(
                    buffer,
                    language=language,
                    prompt=None,
                    temperature=0.0,
                    task="transcribe",
                )
            )
            text = (result.get("text") or "").strip()
            if final:
                tail = text[len(confirmed):].strip()
                if tail:
                    await ws.send_json({"type": "final", "text": tail})
                return
            agreed = _common_prefix(text, previous)
            previous = text
            if len(agreed) > len(confirmed):
                newly = agreed[len(confirmed):].strip()
                confirmed = agreed
                if newly:
                    await ws.send_json({"type": "final", "text": newly})
            partial = text[len(confirmed):].strip()
            if partial:
                await ws.send_json({"type": "partial", "text": partial})
            if buffer.size > MAX_BUFFER_SECONDS * STT_SAMPLE_RATE:
                keep = int(5 * STT_SAMPLE_RATE)
                buffer = buffer[-keep:]
                previous = ""
                confirmed = ""

        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    return
                if msg.get("bytes") is not None:
                    raw = msg["bytes"]
                    if not raw:
                        continue
                    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                    buffer = np.concatenate([buffer, pcm])
                    pending += pcm.size
                    if pending >= CHUNK_SECONDS * STT_SAMPLE_RATE:
                        pending = 0
                        await decode(final=False)
                    continue
                text = msg.get("text")
                if not text:
                    continue
                payload = json.loads(text)
                if payload.get("type") == "config":
                    language = payload.get("language") or language
                elif payload.get("type") == "eof":
                    await decode(final=True)
                    await ws.send_json({"type": "done"})
                    return
        except Exception as exc:
            try:
                await ws.send_json({"type": "error", "detail": str(exc)})
            except Exception:
                pass

    return ["WS /v1/audio/stream"]


__all__ = ["install_generic_stream"]

