# tiny-voca-english voice server

Self-hosted, OpenAI-compatible text-to-speech server for
[oddadmix/tiny-voca-english](https://huggingface.co/oddadmix/tiny-voca-english),
modelled on the sibling `kokoro-voice-server` (same request/response shape,
same 24 kHz mono WAV, so a client already pointing at Kokoro can point here
by changing only the base URL and port).

tiny-voca-english is a 4.54M-parameter English TTS model (ONNX, 21 MB)
with eight voices in four styles, trained from scratch on the tiny-voca
architecture. Text is phonemized by dizione (CMUdict-derived lexicon +
neural G2P), then the ONNX model generates the 24 kHz waveform directly —
no separate vocoder, no GPU, no upstream server process.

| Voice | Style | Gender |
| --- | --- | --- |
| `a000` | Assistant | female |
| `am6` | Assistant | male |
| `nf2` | News | female |
| `nm2` | News | male |
| `sf1` | Story | female |
| `sm3` | Story | male |
| `pf4` | Promo | female |
| `pm2` | Promo | male |

Kokoro ids and the Android app's voice names also work and map onto these
(`af_heart`/`alloy`/`marin` → `a000`, `am_michael`/`onyx` → `am6`,
`bf_*` → `nf2`, `bm_*` → `nm2`, …). See `VOICE_ALIASES` in `proxy/engine.py`.

## 1. Run it

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python scripts\download_model.py   # -> ./tiny-voca-english/ (27 MB)
Copy-Item .env.example .env                       # optional; defaults work as-is
.\start-voice-server.ps1                          # http://127.0.0.1:8882
```

Directly:

```powershell
.venv\Scripts\python -m uvicorn proxy.main:app --host 0.0.0.0 --port 8882
curl -s http://127.0.0.1:8882/health
# {"status":"healthy","provider":"tiny-voca","model":"oddadmix/tiny-voca-english",
#  "sample_rate":24000,"voices":["a000","am6","nf2","nm2","sf1","sm3","pf4","pm2"],...}
```

Port 8882 is chosen so this can run alongside the Kokoro voice server
on its default port 8880; both speak the same OpenAI-compatible shape,
so a client switches between them only by changing the port in its
base URL.
The model loads at startup (about 1–2 s); `/health` returns 503 with the
reason until it is ready. There is no auth — keep it on a private network.

## 2. Speak

```bash
curl -s -X POST http://127.0.0.1:8882/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"tiny-voca-english","voice":"a000","input":"Hello.","response_format":"wav"}' \
  -o hello.wav
```

- `response_format`: `wav` (default, mono 24 kHz PCM16), `pcm` (raw int16),
  `flac`, `ogg`, `mp3`.
- `speed`: OpenAI-style multiplier (1.0 = as predicted, larger is faster).
- Optional extras: `pitch_shift` (semitones) and `pitch_range` (intonation).
- Long text is read sentence by sentence and joined (the model takes at
  most ~500 phonemes per call); a 0.12 s gap is inserted between pieces,
  and the result is peak-normalized to 0.9 like the demo Space.
- Every response carries timing headers: `X-TTS-Voice`, `X-Audio-Duration-Sec`,
  `X-Synthesis-Ms`, `X-Phonemize-Ms`, `X-Inference-Ms`, `X-Chunks`, `X-RTF`,
  `X-Total-Ms`. Responses are buffered (no streaming yet), so time-to-first-byte
  is currently about equal to total time.
- `GET /v1/models` and `GET /v1/audio/voices` answer locally.

## 3. Benchmark: speed and latency

```powershell
.venv\Scripts\python benchmark.py                # direct engine + HTTP if a server is up
.venv\Scripts\python benchmark.py --direct-only
.venv\Scripts\python benchmark.py --http-only --url http://127.0.0.1:8882
```

Measured 2026-12-12 on this machine: Intel i7-8650U (4 cores / 8 threads,
2017 laptop CPU), Windows, Python 3.12, ONNX Runtime 1.32, 4 ONNX threads.
Medians of 5 runs (run-to-run variance is roughly ±15%):

Direct engine (in-process):

| Text | Chars | Audio | Total | Phonemize | Inference | Real-time |
| --- | --- | --- | --- | --- | --- | --- |
| Short, 17 words | 82 | 6.3 s | 143 ms | 2 ms | 141 ms | 44× |
| Short, 25 words | 115 | 7.6 s | 184 ms | 2 ms | 182 ms | 41× |
| Paragraph | 181 | 12.7 s | 433 ms | 4 ms | 427 ms | 29× |
| Long | 434 | 25.9 s | 977 ms | 5 ms | 969 ms | 27× |

Cold load (session + lexicon warmup): ~0.8 s.

HTTP (`POST /v1/audio/speech`, voice `a000`, buffered WAV):

| Text | Audio | Time to first byte | Total | Server synthesis |
| --- | --- | --- | --- | --- |
| Short, 17 words | 6.3 s | 149 ms | 150 ms | 144 ms |
| Short, 25 words | 7.6 s | 212 ms | 202 ms | 207 ms |
| Paragraph | 12.7 s | 463 ms | 464 ms | 456 ms |
| Long | 25.9 s | 1004 ms | 1007 ms | 992 ms |

HTTP overhead over direct synthesis is only a few milliseconds. Phonemizing
is negligible (≤5 ms even for 434 characters); ONNX inference is essentially
the whole cost. Thread scaling on the paragraph text: 1 thread 477 ms,
2 threads 434 ms, 4 threads 423 ms, 8 threads 622 ms — 4 is the sweet spot
here. All eight voices cost the same for the same text (paragraph:
~390–625 ms, 26–31× real time; `sf1` is "slowest" only because it speaks
the text in 17.0 s of audio instead of ~12.5 s).

For context, the model card claims ~322× real time on 4 CPU threads — that
was on much newer hardware. On this 2017 laptop CPU it is 26–44× real time,
which is still far faster than real time: a normal sentence answers in
~150 ms. The Kokoro server's published numbers (different machine) are
4.1–4.5 s for 17 words and 8.5 s for 25 words locally on CPU, and
2.4–3.2 s / 3.6–4.5 s via OpenRouter HeyGen — so locally this model is
roughly one to two orders of magnitude lower-latency than either.

Benchmark audio is written to `samples/bench-*.wav`.

## 4. Put it behind HTTPS (this machine)

nginx runs as a Windows service from `C:\nginx` and proxies
`https://tinyvoca.shivrajan.com` to `127.0.0.1:8882`, with the same
TLS and no-buffering settings as the Kokoro entry. This is already
configured here; the steps below are what was done, kept for rebuilds.

```powershell
# DNS: private Cloudflare WARP address, DNS-only (no orange cloud)
cf dns records create -z shivrajan.com --body '{"type":"A",...}'

# Certificate: DNS-01 through the cf CLI (HTTP-01 cannot reach a WARP address)
$env:EXEC_PATH = "C:\nginx\tools\lego\dns-hook.cmd"
C:\nginx\tools\lego\lego.exe run --accept-tos --email <email> --dns exec `
  --dns.propagation.disable-rns --domains tinyvoca.shivrajan.com `
  --path C:\nginx\conf\lego

# Deploy to C:\nginx\conf\ssl\tinyvoca.shivrajan.com\ and reload
```

- Certificates: `C:\nginx\conf\ssl\tinyvoca.shivrajan.com\{fullchain,privkey}.pem`,
  copied from `C:\nginx\conf\lego\certificates\`
- Issuer: lego in `C:\nginx\tools\lego`, validating through the `cf` CLI
- Renewal: the scheduled task `Nginx Let's Encrypt Renewal` runs daily at
  03:30, renews both `kokoro.shivrajan.com` and `tinyvoca.shivrajan.com`,
  and reloads nginx only when a certificate actually changed
- `nginx.conf.example` holds the server blocks (`/etc/nginx` form for a
  Linux host; the Windows paths are documented in its footer)

The phone must be on the same WARP network as the server. Use
`https://tinyvoca.shivrajan.com` as the Speech Server for this model and
`https://kokoro.shivrajan.com` for Kokoro.

Verified from this machine: `GET /health` returns 200 over validated TLS
(certificate CN=tinyvoca.shivrajan.com, Let's Encrypt, valid ~90 days;
HTTP redirects 301 to HTTPS) and `POST /v1/audio/speech` returns a WAV in
163 ms for a 5.5 s sentence.

## 5. Settings

See `.env.example`: `TINY_VOCA_PORT`, `MODEL_REPO`, `MODEL_DIR`,
`TINY_VOCA_THREADS`, `DEFAULT_VOICE`, `HF_TOKEN`.

## 6. Not yet ported from kokoro-voice-server

- Sentence-by-sentence streaming responses (first audio before the whole
  clip is synthesized) — only worth it for long text at these speeds.
- The `new_generation` rewrite step (chat model answers, then speaks).
- Docker packaging, as in the Kokoro repo.

## 7. Security and credits

No authentication; do not expose it publicly as-is. The model repo, its
dizione phonemizer code and lexicon are Apache-2.0 — see
`tiny-voca-english/LICENSE` and `tiny-voca-english/code/dizione/LICENSE`.
All voices are synthetic; tell listeners audio was generated.
