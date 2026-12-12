"""Speed / latency benchmark for tiny-voca-english.

Direct: loads the ONNX engine in-process and times phonemize vs inference
per text size, a few repeats each (median reported). Also times cold load.

HTTP: if a server is reachable, times POST /v1/audio/speech end to end
and reads back the X-* timing headers the server sends.

Usage:
    .venv\\Scripts\\python benchmark.py                # direct + http if up
    .venv\\Scripts\\python benchmark.py --direct-only
    .venv\\Scripts\\python benchmark.py --http-only --url http://127.0.0.1:8880
    .venv\\Scripts\\python benchmark.py --voice a000 --speed 1.0 --repeats 5
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

TEXTS = [
    ("short (17 words)", "Hello there. How can I help you today? I am ready when you are, just say the word."),
    ("short (25 words)", "Good morning. The meeting has moved to three thirty this afternoon. Please bring the report with you to the office."),
    ("paragraph (~200 chars)", "Markets closed higher on Tuesday, with the main index up 1.2% after a strong quarter for technology stocks. Analysts say the rally may continue into next spring if earnings hold up."),
    ("long (~500 chars)", "Once upon a time, a little girl lived in a wooden house at the edge of a quiet forest. Every morning she walked to the river to fetch water, and every evening she listened to her grandmother tell stories about sailors, mountains, and cities across the sea. One autumn afternoon, she found a small brass key buried beneath the old oak tree, and although she did not know what it opened, she kept it safe in her pocket all the way home."),
]


def median(values: list[float]) -> float:
    return statistics.median(values) if values else 0.0


def run_direct(voice: str, speed: float, repeats: int, write_samples: bool) -> None:
    from proxy.engine import TinyVocaEngine

    print("=== direct engine (in-process ONNX) ===")
    t0 = time.perf_counter()
    engine = TinyVocaEngine()
    print(f"cold load (session + lexicon warmup): {(time.perf_counter() - t0) * 1000:.0f} ms")
    print(f"voices: {', '.join(engine.voices)}  sample_rate: {engine.sample_rate}")
    print()
    print(f"{'text':28s} {'chars':>6s} {'audio s':>8s} {'total ms':>9s} {'phonem.':>8s} {'infer':>8s} {'RTFx':>7s}")
    for index, (label, text) in enumerate(TEXTS):
        totals, phons, infs, durs, rtfs = [], [], [], [], []
        last = None
        for _ in range(repeats):
            last = engine.speak(text, voice, speed)
            totals.append(last.total_ms)
            phons.append(last.phonemize_ms)
            infs.append(last.inference_ms)
            durs.append(last.duration_s)
            rtfs.append(last.rtf)
        print(
            f"{label:28s} {len(text):6d} {median(durs):8.2f} {median(totals):9.1f} "
            f"{median(phons):8.1f} {median(infs):8.1f} {median(rtfs):7.1f}"
        )
        if write_samples and last is not None:
            import soundfile as sf

            out = ROOT / "samples" / f"bench-{index}-{label.split()[0]}-{voice}.wav"
            out.parent.mkdir(exist_ok=True)
            sf.write(str(out), last.audio, last.sample_rate)
            print(f"  -> {out.relative_to(ROOT)}")

    print()
    print("=== all voices, paragraph text, 3 repeats ===")
    text = TEXTS[2][1]
    for v in engine.voices:
        totals, durs = [], []
        for _ in range(3):
            r = engine.speak(text, v, speed)
            totals.append(r.total_ms)
            durs.append(r.duration_s)
        print(f"{v:6s} audio {median(durs):5.2f} s  median {median(totals):7.1f} ms  RTFx {median(durs) / (median(totals) / 1000):.0f}")


def run_http(url: str, voice: str, speed: float, repeats: int) -> None:
    import httpx

    base = url.rstrip("/")
    print(f"\n=== HTTP ({base}) ===")
    try:
        with httpx.Client(timeout=30) as client:
            health = client.get(f"{base}/health")
            print(f"GET /health -> {health.status_code} {health.text[:200]}")
    except Exception as error:
        print(f"server not reachable at {base}: {error}")
        print("start it with .\\start-voice-server.ps1 (or uvicorn) and re-run")
        return

    print(f"{'text':28s} {'audio s':>8s} {'ttfb ms':>9s} {'total ms':>9s} {'server synth':>12s}")
    with httpx.Client(timeout=120) as client:
        for label, text in TEXTS:
            totals = []
            last_headers = {}
            audio_s = 0.0
            first_ms = 0.0
            for _ in range(repeats):
                t0 = time.perf_counter()
                with client.stream(
                    "POST",
                    f"{base}/v1/audio/speech",
                    json={"model": "tiny-voca-english", "voice": voice, "input": text, "response_format": "wav", "speed": speed},
                ) as response:
                    first = None
                    body_parts = []
                    for chunk in response.iter_bytes():
                        if first is None:
                            first = (time.perf_counter() - t0) * 1000
                        body_parts.append(chunk)
                    if response.status_code != 200:
                        print(f"{label}: HTTP {response.status_code} {b''.join(body_parts)[:300]!r}")
                        return
                    last_headers = response.headers
                totals.append((time.perf_counter() - t0) * 1000)
                first_ms = first or 0.0
                audio_s = float(last_headers.get("x-audio-duration-sec") or 0)
            print(
                f"{label:28s} {audio_s:8.2f} {first_ms:9.1f} {median(totals):9.1f} "
                f"{last_headers.get('x-synthesis-ms', '?'):>12s}"
            )
            print(
                f"  headers: phonemize={last_headers.get('x-phonemize-ms')}ms "
                f"inference={last_headers.get('x-inference-ms')}ms rtf={last_headers.get('x-rtf')}x "
                f"chunks={last_headers.get('x-chunks')} voice={last_headers.get('x-tts-voice')}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8880")
    parser.add_argument("--voice", default="a000")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--direct-only", action="store_true")
    parser.add_argument("--http-only", action="store_true")
    parser.add_argument("--no-samples", action="store_true")
    args = parser.parse_args()

    if not args.http_only:
        run_direct(args.voice, args.speed, args.repeats, write_samples=not args.no_samples)
    if not args.direct_only:
        run_http(args.url, args.voice, args.speed, args.repeats)


if __name__ == "__main__":
    main()
