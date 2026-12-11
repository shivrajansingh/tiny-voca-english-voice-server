"""OpenAI-compatible speech service for tiny-voca-english.

Speaks the same shape as the Kokoro voice server's proxy, so a client
already pointing at Kokoro (e.g. the OpenCode Android app's Speech
Server setting) can point at this instead:

    POST /v1/audio/speech  {"model":"tiny-voca-english","voice":"a000",
                            "input":"Hello.","response_format":"wav"}

Audio is mono 24 kHz, same as Kokoro, so nothing is resampled.
Everything else (/health, /v1/models, /v1/audio/voices) answers locally;
there is no upstream process to pass through to.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

try:
    from dotenv import load_dotenv
except ImportError:
    pass
else:
    load_dotenv()

from proxy.engine import VOICE_INFO, TinyVocaEngine

MODEL_ID = os.environ.get("MODEL_REPO", "oddadmix/tiny-voca-english").strip() or "oddadmix/tiny-voca-english"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("tiny-voca-voice-server")

app = FastAPI(title="tiny-voca-voice-server")
engine: TinyVocaEngine | None = None
engine_error: str | None = None
started_at = time.perf_counter()


def get_engine() -> TinyVocaEngine:
    global engine, engine_error
    if engine is None:
        try:
            t0 = time.perf_counter()
            engine = TinyVocaEngine()
            log.info(
                "tiny-voca loaded from %s in %.2f s; voices=%s rate=%s",
                engine.root, time.perf_counter() - t0, ",".join(engine.voices), engine.sample_rate,
            )
        except Exception as error:  # surfaced on /health, not at import time
            engine_error = str(error)
            log.warning("tiny-voca failed to load: %s", error)
            raise
    return engine


@app.on_event("startup")
async def startup() -> None:
    try:
        await asyncio.to_thread(get_engine)
    except Exception:
        pass  # /health reports why


@app.get("/health")
async def health() -> Response:
    if engine is None:
        status = 503 if engine_error else 503
        detail = engine_error or "model is still loading"
        return JSONResponse(
            {"status": "unhealthy", "provider": "tiny-voca", "model": MODEL_ID, "detail": detail},
            status_code=status,
        )
    return JSONResponse(
        {
            "status": "healthy",
            "provider": "tiny-voca",
            "model": MODEL_ID,
            "sample_rate": engine.sample_rate,
            "voices": engine.voices,
            "uptime_s": round(time.perf_counter() - started_at, 1),
        }
    )


@app.get("/v1/models")
async def models() -> Response:
    return JSONResponse(
        {
            "object": "list",
            "data": [
                {
                    "id": "tiny-voca-english",
                    "object": "model",
                    "owned_by": "tiny-voca",
                    "provider": "tiny-voca",
                }
            ],
        }
    )


@app.get("/v1/audio/voices")
async def voices() -> Response:
    eng = engine
    ids = eng.voices if eng else list(VOICE_INFO)
    return JSONResponse(
        {
            "provider": "tiny-voca",
            "model": MODEL_ID,
            "default_voice": (os.environ.get("DEFAULT_VOICE") or "a000").strip() or "a000",
            "voices": [
                {"id": v, **VOICE_INFO.get(v, {"name": v})} for v in ids
            ],
        }
    )


def encode_audio(result, response_format: str) -> tuple[bytes, str]:
    import io

    import soundfile as sf

    fmt = (response_format or "wav").strip().lower()
    if fmt in {"pcm", "raw"}:
        pcm16 = (result.audio * 32767).astype("int16")
        return pcm16.tobytes(), f"audio/pcm;rate={result.sample_rate};channels=1"
    subtype = {"wav": "PCM_16", "flac": None, "ogg": "VORBIS", "mp3": "MPEG"}.get(fmt)
    if fmt not in {"wav", "flac", "ogg", "mp3"}:
        raise ValueError(f"unsupported response_format: {response_format}")
    buffer = io.BytesIO()
    sf.write(buffer, result.audio, result.sample_rate, format=fmt.upper() if fmt != "mp3" else "MP3", subtype=subtype)
    media = {"wav": "audio/wav", "flac": "audio/flac", "ogg": "audio/ogg", "mp3": "audio/mpeg"}[fmt]
    return buffer.getvalue(), media


@app.post("/v1/audio/speech")
async def speech(request: Request) -> Response:
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"detail": "the request body is not JSON"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"detail": "the request body must be an object"}, status_code=400)

    text = str(body.get("input") or "").strip()
    if not text:
        return JSONResponse({"detail": "input text is empty"}, status_code=400)
    try:
        eng = get_engine()
    except Exception as error:
        return JSONResponse({"detail": f"model not loaded: {error}"}, status_code=503)

    voice = str(body.get("voice") or "")
    speed = body.get("speed", 1.0)
    try:
        speed = float(speed) if speed is not None else 1.0
    except (TypeError, ValueError):
        return JSONResponse({"detail": "speed must be a number"}, status_code=400)
    pitch_shift = body.get("pitch_shift", 0.0)
    try:
        pitch_shift = float(pitch_shift) if pitch_shift is not None else 0.0
    except (TypeError, ValueError):
        return JSONResponse({"detail": "pitch_shift must be a number"}, status_code=400)
    pitch_range = body.get("pitch_range", 1.0)
    try:
        pitch_range = float(pitch_range) if pitch_range is not None else 1.0
    except (TypeError, ValueError):
        return JSONResponse({"detail": "pitch_range must be a number"}, status_code=400)

    request_start = time.perf_counter()
    try:
        result = await asyncio.to_thread(
            eng.speak, text, voice, speed, pitch_shift, pitch_range
        )
    except ValueError as error:
        return JSONResponse({"detail": str(error)}, status_code=400)
    except Exception as error:
        log.exception("synthesis failed")
        return JSONResponse({"detail": str(error)}, status_code=502)

    try:
        payload, media_type = encode_audio(result, str(body.get("response_format") or "wav"))
    except Exception as error:
        return JSONResponse({"detail": str(error)}, status_code=400)

    total_ms = (time.perf_counter() - request_start) * 1000
    headers = {
        "X-TTS-Provider": "tiny-voca",
        "X-TTS-Model": MODEL_ID,
        "X-TTS-Voice": result.voice,
        "X-Audio-Format": media_type,
        "X-Audio-Duration-Sec": f"{result.duration_s:.3f}",
        "X-Synthesis-Ms": f"{result.total_ms:.1f}",
        "X-Phonemize-Ms": f"{result.phonemize_ms:.1f}",
        "X-Inference-Ms": f"{result.inference_ms:.1f}",
        "X-Chunks": str(result.chunks),
        "X-RTF": f"{result.rtf:.1f}",
        "X-Total-Ms": f"{total_ms:.1f}",
    }
    log.info(
        "speech voice=%s chars=%s audio=%.2fs synth=%.1fms phonemize=%.1fms inference=%.1fms total=%.1fms rtf=%.1fx chunks=%s",
        result.voice, len(text), result.duration_s, result.total_ms,
        result.phonemize_ms, result.inference_ms, total_ms, result.rtf, result.chunks,
    )
    return Response(payload, media_type=media_type, headers=headers)
