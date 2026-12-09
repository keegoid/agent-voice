# Local agent voice setup

One-command setup for local agent voice on macOS Apple Silicon. It lives in
agent-voice's `setup/` folder and installs the agent-voice checkout it sits in.
(It was the separate `agent-voice-setup` repo until 2026-12-08.)

- `agent-voice` on `127.0.0.1:8880`, managed by launchd, a Claude-started
  session supervisor, or a foreground terminal.
- Qwen3-TTS VoiceDesign through MLX-Audio with `fig_warm_deadpan` as the
  default, `chesapeake_balanced` as the adult male baritone,
  `chesapeake_balanced_female` as its contralto counterpart,
  and `cool_street_deadpan` retained for compatibility (`fig_warm_deadpan` is
  its warmer variant).
- Claude Code progress cues timed like Codex: start, important boundary, and
  closing handoff.
- A final audible synthesis test that loads Qwen and validates the generated
  WAV. A health response alone is not accepted as proof.

The TTS path is
`Claude Code -> agent-speak -> agent-voice -> MLX-Audio -> Qwen3-TTS`.

## Requirements

- macOS on Apple Silicon.
- [Homebrew](https://brew.sh/) already installed.
- A logged-in desktop session, internet access, and roughly 8 GB of free disk
  space. The pinned Qwen model is about 4.2 GB before runtime dependencies and
  caches.

Homebrew is a deliberate prerequisite so executable downloads are installed
through its checksum-verifying package flow. Agent-voice is installed from the
committed `HEAD` of the checkout you run setup from (check out a release tag to
install that release), while every Qwen model blob is verified against its
content-addressed Git or SHA-256 digest. Setup never executes a `curl | sh`
pipeline, keeping it usable on managed work laptops.

## Run

```bash
git clone https://github.com/keegoid/agent-voice
cd agent-voice
./setup/setup.sh
```

Interactive terminal runs ask which default voice to install:

1. `chesapeake_balanced` — adult male British baritone
2. `chesapeake_balanced_female` — adult female British contralto
3. `cool_street_deadpan` — dry, street-smart female voice
4. `fig_warm_deadpan` — the same dry voice, a touch warmer

Press Enter to choose `fig_warm_deadpan`. For automation or noninteractive
runs, pass the choice explicitly; noninteractive runs without a choice use the
same default and never wait for input:

```bash
./setup/setup.sh --voice chesapeake_balanced_female
AGENT_VOICE_SETUP_VOICE=cool_street_deadpan ./setup/setup.sh
```

On a managed Mac where `launchctl bootstrap` is unavailable:

```bash
./setup/setup.sh --service-mode session
```

Session mode adds an asynchronous Claude Code `SessionStart` hook. Opening or
resuming Claude starts a detached supervisor, and the supervisor restarts the
voice server if it exits or the TTS watchdog terminates a wedged process. It
does not require administrator access or launchd. After a reboot, voice becomes
available when Claude Code starts.

If background processes are also restricted, use foreground mode:

```bash
./setup/setup.sh --service-mode foreground
~/.local/bin/agent-voice-session run
```

Keep that terminal open while using voice. Setup temporarily starts the same
supervisor for its real synthesis test, then stops it.

The first run downloads several gigabytes and can take a while. At the end you
should hear:

> Agent voice is installed. Qwen three T T S is running locally, and Claude
> Code is ready to speak progress summaries.

Useful options:

```bash
./setup/setup.sh --dry-run
./setup/setup.sh --no-play
./setup/setup.sh --voice chesapeake_balanced_female
./setup/setup.sh --name Fig --startup-phrase "Alone, code. Synced, the Figment!"
./setup/setup.sh --service-mode session
./setup/setup.sh --service-mode foreground
./setup/setup.sh --no-claude
```

`--no-play` still synthesizes and validates a real WAV; it only suppresses
speaker playback.

## Upgrading from agent-voice-setup

If you installed with the old `agent-voice-setup` repo, run this setup instead.
It is the same installer, moved here: it uses the same state folder
(`~/.agent-voice`) and the same markers, so it recognizes your earlier install
and replaces its own pieces in place instead of adding second copies.

1. Preview first: `./setup/setup.sh --dry-run` prints every change without
   making it.
2. Run it: `./setup/setup.sh`. Every file it is about to change is copied first
   to `~/.agent-voice/backups/setup-<time>/` (see [Rollback](#rollback)).
3. Your old `agent-voice-setup` clone is no longer used. Check it for work of your
   own first (`git status --ignored` and `git log @{u}..` there), then delete it.

| On a re-run | What happens |
|---|---|
| agent-voice in `~/.agent-voice` | Reinstalled from this checkout |
| LaunchAgent, `agent-speak`, session helper | Rewritten, after a backup |
| Its block in `~/.claude/CLAUDE.md` | Replaced in place; the rest of the file is left alone |
| `~/.claude/settings.json` | Its own permission and hooks added only if missing; everything else is kept |
| Startup catchphrase | Kept when you press Enter |
| Default voice | The prompt starts at `fig_warm_deadpan`, not your previous pick: choose it again, or pass `--voice NAME` |
| A cloned voice | Gone: voices are designed from a description now (see [Why not cloned voices](#why-not-cloned-voices)) |

To have a conversation with your agent in this voice, not only hear it, see
[agent-talk](https://github.com/keegoid/agent-talk): its `./setup.sh` finds an
existing agent-voice and adds the ears, the brain and a named agent.

## Installed state

| Path or endpoint | Purpose |
| --- | --- |
| `~/.agent-voice` | App, logs, model cache, and backups |
| `~/.local/bin/agent-speak` | Best-effort helper used by agents |
| `~/.local/bin/agent-voice-summary` | Strict synthesis/playback helper |
| `~/.local/bin/agent-voice-session` | Non-launchd supervisor controls |
| `http://127.0.0.1:8880` | Local agent-voice server |
| `~/.claude/CLAUDE.md` | Managed voice timing instructions |
| `~/.claude/settings.json` | `agent-speak` permission and optional session hook |

The managed block tells Claude to stand down in sessions where the
nr-casework plugin owns speech (support-case directories), so a turn never ends
with two spoken summaries.

Existing Claude files are preserved outside a marked managed block. Before
editing them, setup writes copies under `~/.agent-voice/backups/setup-*`.
The upstream agent-voice installer also backs up the installed app and shims.

### With agent-talk

[agent-talk](https://github.com/keegoid/agent-talk) uses this install as its
mouth and speaks every reply itself. Either setup shape works with it:

- Default setup keeps Claude Code voice cues for your own terminal sessions.
  agent-talk marks the agents it runs (`LIFEOS_NOTIFICATION_CHANNEL=agent-talk`),
  and `agent-speak` stays silent there, so its Work-mode Claude never talks
  over the reply.
- `--no-claude` installs the voice only: no `CLAUDE.md` block, startup phrase
  or `agent-speak` permission, and it removes ones an earlier run wrote. It
  skips the name and phrase questions; agent-talk takes its name from
  `bun setup.ts`. It cannot be combined with LifeOS mode.

### Spoken name and startup phrase

Claude introduces every cue as "Claude Code here." You can pick another name,
and optionally add a phrase spoken once at the start of each new session
(none by default). Interactive runs ask for both; press Enter to keep the
defaults. For automation:

```bash
./setup/setup.sh --name Fig --startup-phrase "Alone, code. Synced, the Figment!"
AGENT_VOICE_SETUP_NAME=Claudette ./setup/setup.sh
```

With those options Claude says "Fig here." before each cue, and a
`SessionStart` hook (matcher `startup`) speaks "Alone, code. Synced, the
Figment!" (no name prefix) when a new session begins. The hook does not fire on
resume, `/clear`, or compaction, and it never fails the session if speech is
offline. Re-run setup to change either; the managed block in
`~/.claude/CLAUDE.md` and the startup hook in `~/.claude/settings.json` are
rewritten in place, and an empty phrase removes the hook. To override the whole prefix instead of just the name:

```bash
AGENT_VOICE_CLAUDE_SPEAKER="My agent here." ./setup/setup.sh
```

## LifeOS

When `~/.claude/LIFEOS/TOOLS/lifeos.ts` exists, setup runs in LifeOS mode
(force it with `--lifeos` or turn it off with `--no-lifeos`). LifeOS owns
`CLAUDE.md` and speaks through its own hooks, so setup writes no cue block and
no startup hook. Instead it installs the bridge from those hooks to
agent-voice:

- `com.keegoid.voice-shim` on `127.0.0.1:31339`, run from
  `~/.agent-voice/lifeos/voice-shim.ts`. Each message is spoken through
  `agent-speak`, so it shares the voice lock with every other agent and uses
  the selected voice. Messages play in order, performance tags such as
  `[dry]` or `<soft>` are dropped, and `POST /voice/stop` stops playback.
- `settings.json`: `env.LIFEOS_VOICE_URL` points at the shim, and
  `--startup-phrase` sets `daidentity.startupCatchphrase`, which the `lifeos`
  launcher speaks at startup.
- Six "voice-split" patches to LifeOS files that send speech to
  `VOICE_BASE` instead of Pulse, whose voice is Fish-only. Each edit is found
  by its anchor text. An applied patch is left alone, and a file whose anchor
  moved is refused and named, never half-edited. The patches are registered in
  `LIFEOS/USER/CONFIG/LocalPatches.json`, so LifeOS's upgrade check reports
  a regression.

After every LifeOS upgrade:

```bash
./setup/setup.sh --lifeos-check   # read-only; non-zero if anything is missing
./setup/setup.sh --lifeos-only    # re-apply the bridge; no reinstall, no download
```

If a patch is refused, LifeOS changed the code around it: update its anchor in
`lifeos/voice-patches.ts`, run `bun test lifeos/`, and run `--lifeos-only`
again. Every touched file is backed up under `~/.agent-voice/backups/` first.

## Why not cloned voices

VoiceDesign re-imagines the speaker from its description on every call, so a
long reply can sound like slightly different takes of the same person. Cloning
one fixed recording with Qwen3-TTS Base removes that drift, and it was tried:
setup recorded a reference and the server cloned it. In a blind listen on eight
emotional lines it lost badly to VoiceDesign. Within a line its pitch moved about
65 Hz against about 95 Hz, it sounded flat, and the quirks that make the voice a
character were gone. It was removed rather than kept as an option.

## Voice audition

Any change that can alter how a voice sounds (an mlx-audio or model bump, a
new voice design) goes through the audition before it reaches the live
install. Run the candidate on a second port, then:

```bash
bun audition/audition.ts --server http://127.0.0.1:8881 --reference http://127.0.0.1:8880
```

It renders eight fixed lines in `fig_warm_deadpan`, measures pitch, length,
speed and Whisper word error rate, and compares them with
`audition/baselines/fig_warm_deadpan.json`. It fails when the median pitch
rises more than 10 Hz on five or more lines, when the pitch peaks rise more
than 15 Hz on average, or when intelligibility drops. This was calibrated on
mlx-audio 0.6.7, which passed every other check but sounded too cute.

A pass is not approval: the tool writes an A/B `play.sh`, and the change ships
only after a listen. Record a new baseline only from a voice that has been
approved by ear:

```bash
bun audition/audition.ts --server http://127.0.0.1:8880 --write-baseline
```

## Server configuration

`setup.sh` takes the committed `HEAD` of the surrounding agent-voice checkout,
with its four-voice `chesapeake_balanced`/`chesapeake_balanced_female`/
`cool_street_deadpan`/`fig_warm_deadpan` catalog, and delegates runtime setup to
agent-voice's own `install.sh`. Uncommitted edits are not installed. The
installer copies only the runtime files (server modules, lifecycle and speech
helpers, locked dependencies, voice catalog, pronunciation configuration), and
setup passes `--without-hermes`, so the Hermes integration stays off this Mac.
The installer remembers that choice, the default voice and the service mode, so
a later `scripts/sync-installed` keeps all three.
The installed server is configured as follows:

1. Application files and an isolated Python environment are installed under
   `~/.agent-voice/app`. MLX-Audio and the rest of the locked Python runtime are
   installed with `uv`.
2. Command shims are written to `~/.local/bin` for `agent-voice`,
   `agent-speak`, and `agent-voice-summary`.
3. Uvicorn starts `agent_voice.server:app`, bound only to `127.0.0.1:8880`.
   In the default `launchd` mode, a LaunchAgent named
   `com.keegoid.agent-voice` owns that process. In `session` and `foreground`
   modes, setup passes `install.sh --no-service`, so no LaunchAgent is written
   or bootstrapped.
4. Every lifecycle mode sets `HF_HOME` to
   `~/.agent-voice/model-cache/huggingface`, keeping model data within the
   managed state directory, and writes logs under `~/.agent-voice/logs`.
   Launchd starts at login. The session supervisor starts from Claude's
   asynchronous `SessionStart` hook. Foreground mode starts only when
   `agent-voice-session run` is active. Both supervisors restart the server if
   it exits.
5. Setup downloads the pinned Qwen3-TTS snapshot into that cache, verifies its
   content-addressed blobs, and confirms the health response reports the
   expected model and exactly the four supported voices.
6. The final test calls the real speech endpoint, optionally plays the result,
   and validates that the response is a plausible WAV rather than accepting a
   health response as proof of synthesis.

The service is loopback-only. It is not exposed to the local network.

## Verification and operations

```bash
curl -fsS http://127.0.0.1:8880/v1/health | jq .
~/.local/bin/agent-voice status
~/.local/bin/agent-voice logs
~/.local/bin/agent-voice restart
~/.local/bin/agent-voice mute
~/.local/bin/agent-voice unmute
~/.local/bin/agent-speak "Claude Code here. This is a manual voice test."
~/.local/bin/agent-voice-session status
~/.local/bin/agent-voice-session restart
~/.local/bin/agent-voice-session logs
```

The `agent-voice-session` commands apply to `session` and `foreground` modes.
Rerunning setup with a different service mode stops the managed session
supervisor, unloads a prior voice LaunchAgent when accessible, and removes only
the setup-managed Claude hook. Unrelated Claude hooks are preserved.

The setup pins Qwen model revision `7d3824abff87e49756bb0f83fb5411de75d160c4`.
The Hugging Face cache is content-addressed. Setup recalculates every snapshot
blob's Git or SHA-256 digest before the model is loaded.

## Rollback

List voice backups or remove the managed runtime with:

```bash
~/.local/bin/agent-voice restore --list
~/.local/bin/agent-voice uninstall
```

Restore the desired `CLAUDE.md` and `settings.json` copies from the reported
`~/.agent-voice/backups/setup-*` directory if you want to remove the Claude
integration as well.

## License

Apache-2.0. See [LICENSE](LICENSE).
