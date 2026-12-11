"""tiny-voca-english synthesis engine (ONNX Runtime, CPU).

Pipeline, same as the model card / demo Space: dizione phonemizes text,
the ONNX model predicts the waveform directly at 24 kHz. Long text is
read sentence by sentence and the audio pieces are joined.

Voice ids are the model's own (a000, am6, nf2, nm2, sf1, sm3, pf4, pm2);
a few friendly aliases (including Kokoro ids the Android app sends)
map onto them.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

VOICE_INFO = {
    "a000": {"style": "Assistant", "gender": "female", "name": "Assistant (F)"},
    "am6": {"style": "Assistant", "gender": "male", "name": "Assistant (M)"},
    "nf2": {"style": "News", "gender": "female", "name": "News (F)"},
    "nm2": {"style": "News", "gender": "male", "name": "News (M)"},
    "sf1": {"style": "Story", "gender": "female", "name": "Story (F)"},
    "sm3": {"style": "Story", "gender": "male", "name": "Story (M)"},
    "pf4": {"style": "Promo", "gender": "female", "name": "Promo (F)"},
    "pm2": {"style": "Promo", "gender": "male", "name": "Promo (M)"},
}

# Kokoro ids / app voice names -> tiny-voca voice, so an app already
# pointing at a Kokoro server keeps working when pointed here.
VOICE_ALIASES = {
    "af_heart": "a000",
    "af_bella": "a000",
    "af_alloy": "a000",
    "bf_emma": "nf2",
    "am_michael": "am6",
    "am_onyx": "am6",
    "bm_george": "nm2",
    "alloy": "a000",
    "marin": "a000",
    "nova": "sf1",
    "shimmer": "a000",
    "coral": "sf1",
    "sage": "a000",
    "aria": "sf1",
    "onyx": "am6",
    "echo": "am6",
    "ash": "am6",
    "adam": "am6",
    "brian": "am6",
    "bill": "am6",
    "liam": "am6",
    "assistant_f": "a000",
    "assistant_m": "am6",
    "news_f": "nf2",
    "news_m": "nm2",
    "story_f": "sf1",
    "story_m": "sm3",
    "promo_f": "pf4",
    "promo_m": "pm2",
}

SENTENCE_END = re.compile(r'''(?:(?<=[.!?…])|(?<=[.!?…]["')\]]))\s+(?=["'(\[]?[A-Z0-9])''')
ABBREVIATION = re.compile(
    r"(?:\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|no|inc|ltd|co|e\.g|i\.e|a\.m|p\.m)|\b[A-Z])\.$",
    re.IGNORECASE,
)
CLAUSE_END = re.compile(r"(?<=[,;:—])\s+")
MAX_CHARS = 3000


def model_dir() -> Path:
    local = os.environ.get("MODEL_DIR", "").strip()
    if local:
        path = Path(local)
        return path if path.is_absolute() else ROOT / path
    return ROOT / "tiny-voca-english"


@dataclass
class Synthesis:
    audio: np.ndarray  # float32 mono at sample_rate, peak-normalized to 0.9
    sample_rate: int
    voice: str
    phonemize_ms: float = 0.0
    inference_ms: float = 0.0
    total_ms: float = 0.0
    chunks: int = 0
    phonemes: list[str] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return len(self.audio) / self.sample_rate if self.sample_rate else 0.0

    @property
    def rtf(self) -> float:
        """Real-time factor: audio seconds per synthesis second. >1 is faster than real time."""
        secs = self.total_ms / 1000.0
        return self.duration_s / secs if secs > 0 else 0.0


class TinyVocaEngine:
    def __init__(self, root: Path | None = None, threads: int | None = None):
        import onnxruntime as ort

        self.root = root or model_dir()
        onnx_dir = self.root / "onnx"
        if not (onnx_dir / "model.onnx").exists():
            raise FileNotFoundError(
                f"{onnx_dir / 'model.onnx'} not found; "
                "download the model first (see README: scripts/download_model.py)"
            )

        meta = json.loads((onnx_dir / "model.json").read_text(encoding="utf-8"))
        self.sample_rate = int(meta["sample_rate"])
        self.voices: list[str] = list(meta["voices"])
        self.max_tokens = int(meta["max_tokens"]) - 12

        os.environ["DIZIONE_DATA"] = str(self.root / "phonemizer")
        code_dir = str(self.root / "code")
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
        import dizione

        self._dizione = dizione

        if threads is None:
            threads = int(os.environ.get("TINY_VOCA_THREADS", "4") or "0")
        options = ort.SessionOptions()
        if threads > 0:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(onnx_dir / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self._run_lock = threading.Lock()
        self._dizione.phonemize("Warm up.")

    def resolve_voice(self, asked: str | None) -> str:
        name = (asked or "").strip().lower()
        if not name:
            return os.environ.get("DEFAULT_VOICE", "a000").strip() or "a000"
        if name in self.voices:
            return name
        if name in VOICE_ALIASES:
            return VOICE_ALIASES[name]
        if name.startswith(("bf_", "nf")):
            return "nf2"
        if name.startswith(("bm_", "nm")):
            return "nm2"
        if name.startswith("am_"):
            return "am6"
        if name.startswith("af_"):
            return "a000"
        if name in {"female", "woman", "girl", "jenny", "bella", "sarah", "alice", "laura", "lily", "matilda"}:
            return "a000"
        if name in {"male", "man", "boy", "george", "daniel", "eric", "harry"}:
            return "am6"
        return self.voices[0]

    def _sentences(self, text: str) -> list[str]:
        text = re.sub(r"\s+", " ", text).strip()
        pieces, last = [], 0
        for match in SENTENCE_END.finditer(text):
            pieces.append(text[last : match.start()])
            last = match.end()
        pieces.append(text[last:])
        parts, current = [], ""
        for piece in pieces:
            current = f"{current} {piece}" if current else piece
            if not ABBREVIATION.search(current):
                parts.append(current)
                current = ""
        if current:
            parts.append(current)
        return [p for p in parts if any(c.isalnum() for c in p)]

    def _fit(self, sentence: str) -> list:
        try:
            result = self._dizione.phonemize(sentence)
        except ValueError:
            return []
        if len(result.ids) <= self.max_tokens:
            return [result]
        clauses = CLAUSE_END.split(sentence)
        if len(clauses) > 1:
            return [u for clause in clauses for u in self._fit(clause)]
        words = sentence.split(" ")
        if len(words) < 2:
            return []
        half = math.ceil(len(words) / 2)
        return self._fit(" ".join(words[:half])) + self._fit(" ".join(words[half:]))

    def _run_one(self, phones, voice_id: int, speed: float, pitch_shift: float, pitch_range: float):
        one = lambda v: np.array([v], dtype=np.float32)  # noqa: E731
        with self._run_lock:
            audio, _ = self.session.run(
                None,
                {
                    "tokens": np.array([phones.ids], dtype=np.int64),
                    "stress": np.array([phones.stress], dtype=np.int64),
                    "voice": np.array([voice_id], dtype=np.int64),
                    "speed": one(speed),
                    "pitch_shift": one(pitch_shift),
                    "pitch_range": one(pitch_range),
                },
            )
        return audio[0]

    def speak(
        self,
        text: str,
        voice: str | None = None,
        speed: float = 1.0,
        pitch_shift_semitones: float = 0.0,
        pitch_range: float = 1.0,
    ) -> Synthesis:
        text = (text or "").strip()[:MAX_CHARS]
        if not text:
            raise ValueError("input text is empty")
        resolved = self.resolve_voice(voice)
        voice_id = self.voices.index(resolved) if resolved in self.voices else 0
        speed = min(max(float(speed), 0.25), 4.0)
        pitch_shift = float(pitch_shift_semitones) * 0.058

        start = time.perf_counter()
        phonemize_ms = 0.0
        inference_ms = 0.0
        waves: list[np.ndarray] = []
        shown: list[str] = []
        gap = np.zeros(int(0.12 * self.sample_rate), dtype=np.float32)
        for sentence in self._sentences(text):
            if sentence[-1] not in ".!?…\"')]":
                sentence += "."
            t0 = time.perf_counter()
            fitted = self._fit(sentence)
            phonemize_ms += (time.perf_counter() - t0) * 1000
            for phones in fitted:
                t1 = time.perf_counter()
                waves.extend(
                    [self._run_one(phones, voice_id, speed, pitch_shift, pitch_range), gap]
                )
                inference_ms += (time.perf_counter() - t1) * 1000
                shown.append(str(phones))
        if not waves:
            raise ValueError("there is nothing to pronounce; try English words")
        audio = np.concatenate(waves[:-1])
        peak = float(np.abs(audio).max()) if len(audio) else 0.0
        if peak > 0:
            audio = audio * (0.9 / peak)
        total_ms = (time.perf_counter() - start) * 1000
        return Synthesis(
            audio=audio.astype(np.float32),
            sample_rate=self.sample_rate,
            voice=resolved,
            phonemize_ms=phonemize_ms,
            inference_ms=inference_ms,
            total_ms=total_ms,
            chunks=len(shown),
            phonemes=shown,
        )
