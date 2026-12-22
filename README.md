# agent-voice

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-macOS%20Apple%20Silicon-black.svg)](#requirements)
[![Python](https://img.shields.io/badge/python-3.12%2B-3776AB.svg)](pyproject.toml)
[![API](https://img.shields.io/badge/API-OpenAI%20speech%20subset-009688.svg)](#api)

Local speech for agent workflows on macOS Apple Silicon. It serves small
OpenAI-compatible speech and transcription endpoints backed by Qwen3-TTS and
Whisper through MLX, plus shell helpers that make voice cues best-effort instead
of task-breaking.

Voice cues make agentic workflows easier to follow when your eyes are elsewhere.
You can be on another screen, or listening from the kitchen, and still know when
an agent starts something risky, gets blocked, or finishes a useful result. The
voice-design prompts also add personality: because generation is probabilistic,
the same preset can sometimes land with surprising energy, emotion, or timing.

## Install

Version 1 supports macOS Apple Silicon only.

### One-command setup (recommended)

```bash
git clone --depth 1 --branch v0.4.0 https://github.com/keegoid/agent-voice &&
  cd agent-voice &&
  ./setup/setup.sh
```

This installs the full stack: Homebrew dependencies, a checksum-verified Qwen
model, Claude Code voice cues, an optional LifeOS voice bridge, and an audible
synthesis test. It is also the install [agent-talk] expects. Add `--no-claude`
for the voice without Claude Code cues. Options and details: [`setup/README.md`].

[agent-talk]: https://github.com/keegoid/agent-talk
[`setup/README.md`]: setup/README.md

### Server only

To install just the speech server, without the Claude Code cues or the
synthesis test:

```bash
tmp="$(mktemp -d)"
git clone --depth 1 --branch v0.4.0 https://github.com/keegoid/agent-voice "$tmp/agent-voice"
UV_PYTHON=3.13 "$tmp/agent-voice/install.sh" --no-codex-config
```

The convenience command does not use shell piping, and it targets a release tag
instead of the moving default branch. For a stricter install, clone or download a
pinned commit, inspect it, then run `./install.sh`. Remote archive installs
require `--archive-sha256 <sha256>`.

## Requirements

- macOS on Apple Silicon.
- Python 3.12 or newer.
- `uv`.
- `git` for the convenience install command.
- `curl`, `jq`, and `afplay` for the shell speech helpers.
- `ffmpeg` for OpenAI-compatible MP3 and Opus speech responses. WAV and FLAC
  responses do not need transcoding.
- Network access for the first install. The installer creates a local virtual
  environment and downloads the MLX runtime/model dependencies into app-managed
  state.
- Disk and memory headroom. Hugging Face currently lists the Qwen3-TTS
  VoiceDesign bf16 repository at about 4.5 GB, and the optional Whisper
  large-v3 MLX STT model at about 3.1 GB. First use downloads model files into
  `~/.agent-voice/model-cache`; runtime inference also needs several GB of unified
  memory, so low-memory Macs may swap or fail under load.

## What Gets Installed

- App state: `~/.agent-voice`
- Command shims: `~/.local/bin/agent-voice`, `agent-speak`,
  `agent-voice-summary`
- LaunchAgent: `com.keegoid.agent-voice`
- Default pronunciation seed: `config/pronunciations.json`, copied to
  `~/.agent-voice/pronunciations.json` only when that state file does not
  already exist
- Optional Codex config block in `~/.codex/AGENTS.md`, only after approval

Before changing an existing file, the installer writes a timestamped backup to
`~/.agent-voice/backups/<id>/`.

If `~/.agent-voice` is deleted, reinstalling from this repository recreates the
app copy, virtualenv, command shims, LaunchAgent, manifest, and seeded
pronunciation defaults. Model files under `model-cache` are redownloaded on
demand. Local logs, restore backups, Paperclip speaker-label cache, and the
current mute toggle are runtime state; losing them does not remove source code,
but it does remove local history and cached/offline conveniences.

## Model Download

The installer does not download the Qwen3-TTS or Whisper model directly. It
installs the Python runtime and MLX dependencies, then launchd starts the local
server. The server downloads and loads
`mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16` the first time
`/v1/audio/speech` needs generation, and
`mlx-community/whisper-large-v3-mlx` on the first transcription request. `/v1/health` stays cheap and does not load either model.
When the MLX checkpoint lacks processor files, `mlx-audio` loads the matching
`openai/whisper-large-v3` processor. Once the models and processor are cached,
set `HF_HUB_OFFLINE=1` to run without Hub access.
`AGENT_VOICE_STT_PROCESSOR_ID` can override that processor repository for local
experiments. A custom processor loads after the upstream attempt. Use only
trusted repositories.

Speech generation defaults to `AGENT_VOICE_TTS_MAX_TOKENS=1200`. There is no
request character cap; inputs longer than `AGENT_VOICE_TTS_MAX_SEGMENT_CHARS`
(default `2400`) are split into bounded synthesis segments and concatenated.
Normal agent cues up to roughly 1200 characters therefore stay in one continuous
generation. Necessary long-input segments reset the same per-voice MLX seed;
`AGENT_VOICE_TTS_SEED` changes that deterministic seed base. If a generated
segment is implausibly short for the text length, the server retries the same
continuous segment once with more conservative sampling. It never falls back to
separate sentence requests, because that can change speaker character mid-cue.
The short-clip detector also covers terse agent status cues and clips that speak
only at the beginning then continue as silence. If the continuous retry remains
collapsed, the server rejects the clip instead of returning inconsistent audio.
Tune it with
`AGENT_VOICE_TTS_SUSPICIOUS_MIN_WORDS`,
`AGENT_VOICE_TTS_SUSPICIOUS_MAX_WORDS_PER_SECOND`, and
`AGENT_VOICE_TTS_SUSPICIOUS_MIN_SECONDS` if needed. The detector measures
the longest contiguous active-speech span using `AGENT_VOICE_TTS_ACTIVITY_WINDOW_SECONDS`,
`AGENT_VOICE_TTS_ACTIVITY_MIN_RMS`, and
`AGENT_VOICE_TTS_ACTIVITY_RELATIVE_RMS`.
Segment joins use `AGENT_VOICE_TTS_SEGMENT_SILENCE_SECONDS=0.18` by default.
MLX generation runs incrementally with
`AGENT_VOICE_TTS_STREAMING_INTERVAL_SECONDS=2`, allowing the output-duration
guard to stop runaway generation before the full token budget is exhausted.
The reasonable-duration guard defaults to twice the generous expected duration;
`AGENT_VOICE_TTS_MAX_EXPECTED_DURATION_MULTIPLIER` overrides that multiplier.
The HTTP response remains buffered as one audio file. Successful responses
include `Server-Timing` phases for model loading, generation-lock queueing,
synthesis, and encoding, plus `X-Agent-Voice-Audio-Seconds` and
`X-Agent-Voice-Segments`; the same phase data is written to the server log.
During active synthesis, the server starts a wall-clock watchdog helper process
(`AGENT_VOICE_TTS_WATCHDOG_SECONDS=300` by default). If the MLX generator gets
wedged inside one serialized TTS request, the helper terminates the server so
launchd restarts a clean process instead of leaving later agent cues stuck
behind the TTS lock. `AGENT_VOICE_TTS_WATCHDOG_KILL_GRACE_SECONDS=5` controls
the SIGTERM-to-SIGKILL grace period. Set the watchdog budget to `0` to disable
it for local debugging.

The launchd service sets `HF_HOME` to
`~/.agent-voice/model-cache/huggingface`, so Hugging Face/MLX model files are
kept under `~/.agent-voice/model-cache` for fresh installs.

## Commands

```bash
agent-voice status
agent-voice start
agent-voice stop
agent-voice restart
agent-voice logs
agent-voice mute
agent-voice mute status
agent-voice mute toggle
agent-voice unmute
agent-voice configure hermes
agent-voice restore --list
agent-voice restore
agent-voice restore --backup <id>
agent-voice uninstall
```

`agent-speak "message"` is intentionally safe: if the server is offline, it
logs and exits successfully so the calling task can continue.
When `agent-speak` runs inside Paperclip with `PAPERCLIP_*` runtime variables,
it prepends a concise speaker label such as `DEV CEO` or `DEV review-agent`
to the spoken text. Set `AGENT_VOICE_SPEAKER_LABEL` to override that label, or
`AGENT_VOICE_SPEAKER_LABEL_ENABLED=0` to disable prefixing.
To avoid stale audio backlog, concurrent `agent-speak` calls wait up to five
seconds for the voice lock by default, then skip. Override with
`AGENT_VOICE_SPEAK_LOCK_WAIT_SECONDS`.
`agent-voice mute` is a persistent master mute for local speech generation.
While muted, `/v1/audio/speech` returns valid silent audio without loading the
TTS model, and `agent-voice-summary` exits before generating or playing audio.
Use `AGENT_VOICE_*` environment variables for configuration.
Playback is bounded separately from generation: `agent-voice-summary` refuses to
play generated WAVs longer than 180 seconds by default and exits with code 64
when that guard fires, then bounds `afplay` with a timeout capped by that same
limit. Use `AGENT_VOICE_MAX_PLAYBACK_SECONDS` or `--max-playback-seconds` to
change the refusal cap, and `AGENT_VOICE_PLAYBACK_TIMEOUT_SECONDS` or
`--play-timeout` to override only the `afplay` wait once playback starts.

Uninstall removes only shims that point at the managed `agent-voice` install. If
an earlier shim was backed up during install, uninstall restores that previous
file instead of deleting it.

## API

Health:

```bash
curl -fsS http://127.0.0.1:8880/v1/health
```

PAI-compatible desktop notification and playback:

```bash
curl -fsS http://127.0.0.1:8880/notify \
  -H 'Content-Type: application/json' \
  -d '{"title":"PAI Notification","message":"The agent finished the task.","voice_id":"chesapeake_balanced","voice_enabled":true}'
```

Compatibility aliases are also available at `/notify/personality` and `/pai`.
These endpoints display a macOS desktop notification, then generate WAV speech
with the same Qwen3 runtime and play it locally with `afplay`. They preserve old
PAI notification payload fields: `title`, `message`, `voice_id`, `voice_name`,
`voice_enabled`, optional `instruct`, and `language`. Unknown old voice ids fall
back to the configured default voice unless a custom `instruct` is supplied.
Pronunciation replacements are loaded from
`~/.agent-voice/pronunciations.json`, or from `AGENT_VOICE_PRONUNCIATIONS_PATH`
when set:

```json
{
  "replacements": [
    { "term": "PAI", "phonetic": "pie" },
    { "term": "ISC", "phonetic": "I S C" }
  ]
}
```

Notify playback is serialized and bounded by
`AGENT_VOICE_NOTIFY_QUEUE_MAX_DEPTH=3` by default. Tune defaults with
`AGENT_VOICE_NOTIFY_DEFAULT_VOICE`, `AGENT_VOICE_NOTIFY_DESKTOP`,
`AGENT_VOICE_NOTIFY_RATE_LIMIT`, and `AGENT_VOICE_NOTIFY_PLAYBACK_TIMEOUT_SECONDS`.
If a trusted local proxy fronts the loopback service, set
`AGENT_VOICE_NOTIFY_TRUST_XFF=1` to rate-limit by `X-Forwarded-For`.
`AGENT_VOICE_NOTIFY_RATE_CLIENT_LIMIT=256` bounds the number of remembered
clients inside each rate-limit window. Trusted forwarded headers use the
left-most valid IP; malformed values fall back to the direct client address.

Mute state:

```bash
curl -fsS http://127.0.0.1:8880/v1/mute
curl -fsS http://127.0.0.1:8880/v1/mute \
  -H 'Content-Type: application/json' \
  -d '{"muted":true}'
curl -fsS -X POST http://127.0.0.1:8880/v1/mute/toggle
```

Speech:

```bash
curl -fsS http://127.0.0.1:8880/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts","input":"The agent finished the task.","voice":"chesapeake_balanced","response_format":"wav","max_tokens":1200}' \
  -o speech.wav
```

OpenAI-compatible speech `response_format` values:

- `wav`
- `mp3`
- `opus`
- `flac`

MP3 and Opus responses require `ffmpeg` on `PATH`.

The server uses conservative Qwen3 sampling defaults for more stable speaker identity:
`AGENT_VOICE_TTS_TEMPERATURE` (default `0.7`),
`AGENT_VOICE_TTS_TOP_P` (default `0.95`), and
`AGENT_VOICE_TTS_REPETITION_PENALTY` (default `1.05`). Retry attempts use the
`AGENT_VOICE_TTS_RETRY_*` variants, with retry temperature defaulting to `0.6`.
Before encoding, generated waveforms are
sanitized and peak-limited with `AGENT_VOICE_TTS_PEAK_LIMIT` (default `0.98`).
The generation watchdog is reported in health as `tts_watchdog_seconds`.

### Conversational input

Voice-only users need no extra setup. Whisper loads on demand and shares
the MLX worker with speech generation, so a turn can wait for active synthesis.
Check for `stt_turn_format: "pcm_s16le_16000_mono"` in `GET /v1/health`
without loading either model.

For English voice turns, POST raw 16 kHz mono signed 16-bit little-endian PCM
to `/v1/audio/turns` with `Content-Type: audio/pcm`. The response is a single
JSON object with a `text` string. The server handles this path in memory.
Send files with headers (including WAV) to the multipart endpoint below.

### File transcription

```bash
curl -fsS http://127.0.0.1:8880/v1/audio/transcriptions \
  -F file=@speech.wav \
  -F model=mlx-community/whisper-large-v3-mlx \
  -F language=en
```

The transcription response is newline-delimited JSON, buffered before it is sent.
Version 1 does not stream partial transcription results. The `model` field must
be `mlx-community/whisper-large-v3-mlx`; short aliases are rejected so callers do
not accidentally invoke a different local model. Advanced generation knobs are
passed through to the installed MLX runtime when supported and ignored with a
server-side log line when that runtime does not accept them.
Legacy client fields `frame_threshold` and `prefill_step_size` are accepted for
compatibility but are not forwarded to the current MLX Whisper runtime.

Public voices:

- `chesapeake_balanced` (default unless `install.sh --default-voice NAME` set another)
- `chesapeake_balanced_female`
- `cool_street_deadpan`
- `fig_warm_deadpan`

## Hermes Agent

Hermes Agent can use `agent-voice` through its existing OpenAI-compatible TTS
backend. No Hermes code patch is required; point Hermes at the local server and
give it any non-empty audio API key.

With `agent-voice` installed and running, configure the default Hermes home:

```bash
agent-voice configure hermes --restart-gateway
```

Preview first:

```bash
agent-voice configure hermes --dry-run
```

That command backs up the existing Hermes files, then writes this TTS config to
`~/.hermes/config.yaml`:

```yaml
tts:
  provider: openai
  openai:
    model: qwen3-tts
    voice: chesapeake_balanced
    base_url: http://127.0.0.1:8880/v1

voice:
  auto_tts: true
```

It also ensures `~/.hermes/.env` contains:

```bash
VOICE_TOOLS_OPENAI_KEY=agent-voice-local
```

The key is only a local bearer token placeholder; `agent-voice` does not require
a real OpenAI key when bound to loopback. Hermes requests MP3 for normal output
and Opus for Telegram-style voice messages, both of which `agent-voice`
supports. MP3 and Opus require `ffmpeg` on `PATH`.

Manual setup is the same edit: set the `tts` block above, set
`VOICE_TOOLS_OPENAI_KEY`, then restart any running Hermes gateway:

```bash
hermes gateway restart
```

See [docs/hermes.md](docs/hermes.md) for restore options and extra flags such as
`--hermes-home`, `--voice`, and `--auto-tts false`.

## Development

On macOS Apple Silicon, use Python 3.13 and the MLX extra for the full test suite:

```bash
uv sync --python 3.13 --extra mlx --group dev
uv run --python 3.13 --extra mlx pytest -q
```

For setup changes, also run `bash setup/tests/test_setup.sh`.

To run a development server alongside an installed service, use a separate port:

```bash
uv run --python 3.13 --extra mlx uvicorn agent_voice.server:app --host 127.0.0.1 --port 8881
```

Use a topic branch and standard Git/GitHub commands, or your preferred
contributor tools. Fork the repository if you need push access and commit with
your configured identity. Open a pull request through GitHub or `gh pr create`.
Include a description of the change and the checks you ran. See
[AGENT_GUIDE.md](AGENT_GUIDE.md) for contributor instructions.

After a PR is merged and local `main` is synced, update the installed launchd
runtime from the checked-out source with:

```bash
scripts/sync-installed --from main --test
```

The sync command refuses dirty source trees by default, runs the installer
non-interactively, writes `~/.agent-voice/install-manifest.json`, restarts via
the installer, and verifies `/v1/health`. The installer keeps the installed
default voice and service choice, so syncing never resets them.

## License

Apache-2.0. The Qwen3-TTS model used by this project is Apache-2.0 licensed.
