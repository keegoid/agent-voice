#!/usr/bin/env bash
# Install the verified local agent-voice stack on macOS Apple Silicon.

set -Eeuo pipefail

readonly AGENT_VOICE_REPO_URL="https://github.com/keegoid/agent-voice.git"
readonly AGENT_VOICE_COMMIT="7deef1b7472196559d9c9c74d2b768af9bf729bd"
readonly AGENT_VOICE_TREE_SHA256="d59c64e7deef31d0e5cc220402deb556941a8ffc3b219a72258ca33e7bea9959"
readonly QWEN_MODEL_ID="mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16"
readonly QWEN_MODEL_REVISION="7d3824abff87e49756bb0f83fb5411de75d160c4"
readonly VOICE_SERVER_URL="http://127.0.0.1:8880"
readonly DEFAULT_VOICE="chesapeake_balanced"
readonly SETUP_DEFAULT_VOICE="fig_warm_deadpan"
readonly CLAUDE_BLOCK_BEGIN="<!-- agent-voice-setup:claude-begin -->"
readonly CLAUDE_BLOCK_END="<!-- agent-voice-setup:claude-end -->"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_DIR="${AGENT_VOICE_HOME:-$HOME/.agent-voice}"
SOURCE_DIR="$STATE_DIR/sources/${AGENT_VOICE_COMMIT:0:12}"
NO_SERVICE_PATCH="$SCRIPT_DIR/patches/agent-voice-no-service.patch"
AGENT_VOICE_OVERLAY="$SCRIPT_DIR/overlays"
SESSION_HELPER_SOURCE="$SCRIPT_DIR/scripts/agent-voice-session"
BACKUP_ID="setup-$(date '+%Y%m%d%H%M%S')-$$"
BACKUP_DIR="$STATE_DIR/backups/$BACKUP_ID"
CLAUDE_DIR="$HOME/.claude"
CLAUDE_INSTRUCTIONS="$CLAUDE_DIR/CLAUDE.md"
CLAUDE_SETTINGS="$CLAUDE_DIR/settings.json"
LOCAL_BIN="$HOME/.local/bin"
AGENT_SPEAK="$LOCAL_BIN/agent-speak"
AGENT_VOICE_SUMMARY="$LOCAL_BIN/agent-voice-summary"
AGENT_VOICE_SESSION="$LOCAL_BIN/agent-voice-session"
AGENT_SPEAK_BIN="$STATE_DIR/bin/agent-speak"
AGENT_VOICE_SUMMARY_BIN="$STATE_DIR/bin/agent-voice-summary"
AGENT_VOICE_SESSION_BIN="$STATE_DIR/bin/agent-voice-session"
LAUNCHD_LABEL="com.keegoid.agent-voice"
LAUNCHD_PLIST="$HOME/Library/LaunchAgents/$LAUNCHD_LABEL.plist"
DRY_RUN=0
PLAY_TEST=1
SERVICE_MODE="launchd"
SELECTED_VOICE="${AGENT_VOICE_SETUP_VOICE:-}"
readonly DEFAULT_AGENT_NAME="Claude Code"
AGENT_NAME="${AGENT_VOICE_SETUP_NAME:-}"
STARTUP_PHRASE="${AGENT_VOICE_SETUP_STARTUP_PHRASE-}"
STARTUP_PHRASE_SET="${AGENT_VOICE_SETUP_STARTUP_PHRASE+1}"
FOREGROUND_SERVICE_STARTED=0
TEMP_ROOT=""

# LifeOS mode: detected from the LifeOS launcher, or forced with --lifeos /
# --no-lifeos. LifeOS owns CLAUDE.md and speaks through its own hooks, so this
# script owns only the bridge from those hooks to agent-voice.
LIFEOS_MODE="${AGENT_VOICE_SETUP_LIFEOS:-auto}"
LIFEOS_ONLY=0
LIFEOS_CHECK=0
LIFEOS_LAUNCHER="$CLAUDE_DIR/LIFEOS/TOOLS/lifeos.ts"
LIFEOS_SOURCE="$SCRIPT_DIR/lifeos"
LIFEOS_STATE="$STATE_DIR/lifeos"
VOICE_SHIM_PORT="31339"
VOICE_SHIM_URL="http://127.0.0.1:$VOICE_SHIM_PORT"
VOICE_SHIM_LABEL="com.keegoid.voice-shim"
VOICE_SHIM_PLIST="$HOME/Library/LaunchAgents/$VOICE_SHIM_LABEL.plist"
LIFEOS_PATCHED_FILES=(
  "LIFEOS/PULSE/endpoint.ts"
  "hooks/PromptProcessing.hook.ts"
  "hooks/EventLogger.hook.ts"
  "hooks/handlers/VoiceNotification.ts"
  "hooks/VoiceMode.hook.ts"
  "LIFEOS/TOOLS/lifeos.ts"
  "LIFEOS/USER/CONFIG/LocalPatches.json"
)

usage() {
  cat <<'USAGE'
Usage: ./setup.sh [options]

Options:
  --service-mode MODE  Server lifecycle: launchd (default), session, or foreground.
  --voice NAME         Default voice: chesapeake_balanced,
                       chesapeake_balanced_female, cool_street_deadpan, or
                       fig_warm_deadpan.
  --name NAME          Name Claude speaks as: "NAME here." (default: Claude Code).
  --startup-phrase TEXT
                       Phrase spoken once at session start (default: none).
  --lifeos            Force LifeOS mode (default: detected from ~/.claude/LIFEOS).
  --no-lifeos         Force plain Claude Code mode even when LifeOS is present.
  --lifeos-only       Only (re)apply the LifeOS voice bridge: shim, settings,
                       and hook patches. Run this after every LifeOS upgrade.
  --lifeos-check      Report the LifeOS voice bridge and exit non-zero if any
                       part is missing. Changes nothing.
  --dry-run           Print the planned operations without changing the laptop.
  --no-play           Generate and validate the test WAV without playing it.
  -h, --help          Show this help.

Use session mode when launchd is unavailable. Claude Code will start a
restart-capable supervisor from an asynchronous SessionStart hook. Foreground
mode installs the same supervisor but requires `agent-voice-session run` in a
terminal whenever voice is wanted.
USAGE
}

say() {
  printf '%s\n' "$*"
}

die() {
  printf 'setup: %s\n' "$*" >&2
  exit 1
}

would() {
  printf 'dry-run:'
  printf ' %q' "$@"
  printf '\n'
}

run() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    would "$@"
  else
    "$@"
  fi
}

file_mode() {
  local target="$1"
  local mode=""

  if [[ -x /usr/bin/stat ]]; then
    mode="$(/usr/bin/stat -f '%Lp' "$target" 2>/dev/null)" || mode=""
  fi
  if [[ -z "$mode" ]]; then
    mode="$(stat -c '%a' "$target" 2>/dev/null)" || mode=""
  fi
  [[ "$mode" =~ ^[0-7]{3,4}$ ]] ||
    die "could not determine file mode for $target"
  printf '%s\n' "$mode"
}

cleanup() {
  if [[ "$FOREGROUND_SERVICE_STARTED" -eq 1 && -x "$AGENT_VOICE_SESSION" ]]; then
    "$AGENT_VOICE_SESSION" stop >/dev/null 2>&1 || true
  fi
  if [[ -n "$TEMP_ROOT" && -d "$TEMP_ROOT" ]]; then
    rm -rf -- "$TEMP_ROOT"
  fi
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --service-mode)
        [[ $# -ge 2 ]] || die "missing value for --service-mode"
        SERVICE_MODE="$2"
        shift 2
        ;;
      --voice)
        [[ $# -ge 2 ]] || die "missing value for --voice"
        SELECTED_VOICE="$2"
        shift 2
        ;;
      --name)
        [[ $# -ge 2 ]] || die "missing value for --name"
        AGENT_NAME="$2"
        shift 2
        ;;
      --startup-phrase)
        [[ $# -ge 2 ]] || die "missing value for --startup-phrase"
        STARTUP_PHRASE="$2"
        STARTUP_PHRASE_SET=1
        shift 2
        ;;
      --lifeos)
        LIFEOS_MODE="on"
        shift
        ;;
      --no-lifeos)
        LIFEOS_MODE="off"
        shift
        ;;
      --lifeos-only)
        LIFEOS_ONLY=1
        LIFEOS_MODE="on"
        shift
        ;;
      --lifeos-check)
        LIFEOS_CHECK=1
        LIFEOS_MODE="on"
        shift
        ;;
      --dry-run)
        DRY_RUN=1
        shift
        ;;
      --no-play)
        PLAY_TEST=0
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        usage >&2
        die "unknown option: $1"
        ;;
    esac
  done
  case "$SERVICE_MODE" in
    launchd|session|foreground) ;;
    *) die "invalid service mode: $SERVICE_MODE (expected launchd, session, or foreground)" ;;
  esac
}

set_selected_voice_from_choice() {
  local choice="$1"

  case "$choice" in
    1) SELECTED_VOICE="chesapeake_balanced" ;;
    2) SELECTED_VOICE="chesapeake_balanced_female" ;;
    3) SELECTED_VOICE="cool_street_deadpan" ;;
    ""|4) SELECTED_VOICE="fig_warm_deadpan" ;;
    *) die "invalid voice selection: $choice (expected 1, 2, 3, or 4)" ;;
  esac
}

select_setup_voice() {
  local choice=""

  if [[ -z "$SELECTED_VOICE" ]]; then
    if [[ -t 0 ]]; then
      printf '%s\n' "Choose the default agent voice:"
      printf '%s\n' "  1) Chesapeake Balanced — adult male British baritone"
      printf '%s\n' "  2) Chesapeake Balanced Female — adult female British contralto"
      printf '%s\n' "  3) Cool Street Deadpan — dry, street-smart female voice"
      printf '%s\n' "  4) Fig Warm Deadpan — the same dry voice, a touch warmer (default)"
      printf '%s' "Selection [4]: "
      IFS= read -r choice || choice=""
      set_selected_voice_from_choice "$choice"
    else
      SELECTED_VOICE="$SETUP_DEFAULT_VOICE"
    fi
  fi

  case "$SELECTED_VOICE" in
    chesapeake_balanced|chesapeake_balanced_female|cool_street_deadpan|fig_warm_deadpan) ;;
    *) die "invalid voice: $SELECTED_VOICE" ;;
  esac
  say "Selected voice: $SELECTED_VOICE"
}

select_agent_identity() {
  if lifeos_enabled; then
    # LifeOS names the DA and speaks its own closers; only the launcher's
    # startup catchphrase is ours to set, and an empty answer keeps it.
    if [[ -t 0 && -z "$STARTUP_PHRASE_SET" && "$LIFEOS_ONLY" -eq 0 ]]; then
      printf '%s' "LifeOS startup catchphrase [keep current]: "
      IFS= read -r STARTUP_PHRASE || STARTUP_PHRASE=""
    fi
    case "$STARTUP_PHRASE" in
      *$'\n'*|*$'\r'*) die "startup phrase must be a single line" ;;
    esac
    [[ -z "$STARTUP_PHRASE" ]] || say "Startup catchphrase: $STARTUP_PHRASE"
    return 0
  fi
  if [[ -t 0 ]]; then
    if [[ -z "$AGENT_NAME" ]]; then
      printf '%s' "Name Claude speaks as [$DEFAULT_AGENT_NAME]: "
      IFS= read -r AGENT_NAME || AGENT_NAME=""
    fi
    if [[ -z "$STARTUP_PHRASE_SET" ]]; then
      printf '%s' "Spoken startup phrase, e.g. Alone, code. Synced, the Figment! [none]: "
      IFS= read -r STARTUP_PHRASE || STARTUP_PHRASE=""
    fi
  fi
  AGENT_NAME="${AGENT_NAME:-$DEFAULT_AGENT_NAME}"

  case "$AGENT_NAME$STARTUP_PHRASE" in
    *$'\n'*|*$'\r'*) die "agent name and startup phrase must be a single line" ;;
  esac
  say "Spoken name: $AGENT_NAME here."
  if [[ -n "$STARTUP_PHRASE" ]]; then
    say "Startup phrase: $STARTUP_PHRASE"
  fi
}

require_platform() {
  [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]] ||
    die "this installer supports macOS on Apple Silicon only"

  command -v brew >/dev/null || die \
    "Homebrew is required. Install it from https://brew.sh, then rerun setup.sh."
  for command_name in git curl shasum awk; do
    command -v "$command_name" >/dev/null || die "$command_name is required"
  done
}

ensure_formula() {
  local formula="$1"
  if brew list --formula "$formula" >/dev/null 2>&1; then
    say "Homebrew formula already installed: $formula"
    return 0
  fi
  run brew install "$formula"
}

install_dependencies() {
  say "Installing checksummed Homebrew dependencies"
  ensure_formula uv
  ensure_formula jq
  ensure_formula ffmpeg
}

verify_agent_voice_source() {
  local source="$1"
  local actual_commit actual_tree
  actual_commit="$(git -C "$source" rev-parse HEAD)"
  [[ "$actual_commit" == "$AGENT_VOICE_COMMIT" ]] ||
    die "agent-voice commit mismatch: expected $AGENT_VOICE_COMMIT, got $actual_commit"

  actual_tree="$(git -C "$source" ls-tree -r HEAD | shasum -a 256 | awk '{print $1}')"
  [[ "$actual_tree" == "$AGENT_VOICE_TREE_SHA256" ]] ||
    die "agent-voice tree checksum mismatch: expected $AGENT_VOICE_TREE_SHA256, got $actual_tree"
}

clone_agent_voice() {
  local clone_parent staged_source

  if [[ -d "$SOURCE_DIR/.git" ]]; then
    say "Verifying existing pinned agent-voice clone"
    verify_agent_voice_source "$SOURCE_DIR"
    return 0
  fi
  [[ ! -e "$SOURCE_DIR" ]] || die "source path exists but is not a git clone: $SOURCE_DIR"

  if [[ "$DRY_RUN" -eq 1 ]]; then
    would git clone "$AGENT_VOICE_REPO_URL" "$SOURCE_DIR"
    would git -C "$SOURCE_DIR" checkout --detach "$AGENT_VOICE_COMMIT"
    would verify-agent-voice-tree "$AGENT_VOICE_TREE_SHA256"
    return 0
  fi

  clone_parent="$(dirname "$SOURCE_DIR")"
  mkdir -p "$clone_parent"
  staged_source="$TEMP_ROOT/agent-voice"
  git clone --no-checkout "$AGENT_VOICE_REPO_URL" "$staged_source"
  git -C "$staged_source" checkout --detach "$AGENT_VOICE_COMMIT"
  verify_agent_voice_source "$staged_source"
  mv "$staged_source" "$SOURCE_DIR"
  say "Cloned verified agent-voice commit $AGENT_VOICE_COMMIT"
}

is_managed_session_helper() {
  local helper="$1"
  grep -Fq '# agent-voice-setup-session-supervisor' "$helper" 2>/dev/null
}

stop_managed_session_supervisor() {
  if [[ -x "$AGENT_VOICE_SESSION" ]] && is_managed_session_helper "$AGENT_VOICE_SESSION"; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      would "$AGENT_VOICE_SESSION" stop
    else
      "$AGENT_VOICE_SESSION" stop >/dev/null 2>&1 || true
    fi
  fi
}

remove_managed_session_helper() {
  if [[ -e "$AGENT_VOICE_SESSION" ]] && is_managed_session_helper "$AGENT_VOICE_SESSION"; then
    backup_path "$AGENT_VOICE_SESSION"
    run rm -f -- "$AGENT_VOICE_SESSION"
  fi
}

disable_launchd_for_fallback() {
  local domain
  domain="gui/$(id -u)"

  if command -v launchctl >/dev/null 2>&1 && \
    launchctl print "$domain/$LAUNCHD_LABEL" >/dev/null 2>&1; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      would launchctl bootout "$domain/$LAUNCHD_LABEL"
    else
      launchctl bootout "$domain/$LAUNCHD_LABEL" ||
        die "could not stop the existing $LAUNCHD_LABEL service"
    fi
  fi
  if [[ -e "$LAUNCHD_PLIST" ]]; then
    backup_path "$LAUNCHD_PLIST"
    run rm -f -- "$LAUNCHD_PLIST"
  fi
}

prepare_service_transition() {
  case "$SERVICE_MODE" in
    launchd)
      stop_managed_session_supervisor
      remove_managed_session_helper
      ;;
    session|foreground)
      stop_managed_session_supervisor
      disable_launchd_for_fallback
      ;;
  esac
}

strip_agent_voice_configure_command() {
  local target="$1"
  local rendered original_mode

  original_mode="$(file_mode "$target")" || return 1
  rendered="$(mktemp "$TEMP_ROOT/agent-voice-cli.XXXXXX")"
  awk '
    /^  configure / { next }
    $0 == "  configure)" { skip = 1; next }
    $0 == "  restore)" { skip = 0 }
    !skip { print }
  ' "$target" >"$rendered"
  chmod "$original_mode" "$rendered" || return 1
  mv "$rendered" "$target"
}

prepare_install_source() {
  local patched_source="$TEMP_ROOT/agent-voice-install"
  local source_archive="$TEMP_ROOT/agent-voice-source.tar"
  local relative rendered original_mode

  [[ -f "$AGENT_VOICE_OVERLAY/agent_voice/voices.py" ]] ||
    die "missing agent-voice overlay: $AGENT_VOICE_OVERLAY"
  [[ -f "$NO_SERVICE_PATCH" ]] || die "missing no-service patch: $NO_SERVICE_PATCH"
  git -C "$SOURCE_DIR" archive --format=tar HEAD -o "$source_archive" \
    install.sh \
    pyproject.toml \
    uv.lock \
    README.md \
    agent_voice/__init__.py \
    agent_voice/mute_state.py \
    agent_voice/server.py \
    agent_voice/voices.py \
    config/pronunciations.json \
    scripts/agent-voice \
    scripts/agent-speak \
    scripts/agent-voice-summary
  mkdir -p "$patched_source"
  tar -xf "$source_archive" -C "$patched_source"
  cp "$AGENT_VOICE_OVERLAY/README.md" "$patched_source/README.md"
  cp "$AGENT_VOICE_OVERLAY/agent_voice/voices.py" "$patched_source/agent_voice/voices.py"
  # The pinned commit runs all MLX work on one thread (agent-voice PR #25, kept by #26).
  grep -Fq "def _on_mlx_thread(" "$patched_source/agent_voice/server.py" ||
    die "the pinned agent-voice server lacks the one-MLX-thread fix"
  strip_agent_voice_configure_command "$patched_source/scripts/agent-voice"
  for relative in \
    agent_voice/server.py \
    scripts/agent-speak \
    scripts/agent-voice-summary
  do
    original_mode="$(file_mode "$patched_source/$relative")" || return 1
    rendered="$(mktemp "$TEMP_ROOT/voice-default.XXXXXX")"
    sed "s/$DEFAULT_VOICE/$SELECTED_VOICE/g" \
      "$patched_source/$relative" >"$rendered"
    grep -Fq "$SELECTED_VOICE" "$rendered" ||
      die "could not set selected voice in $relative"
    chmod "$original_mode" "$rendered" || return 1
    mv "$rendered" "$patched_source/$relative"
  done
  if [[ "$SERVICE_MODE" != "launchd" ]]; then
    git -C "$patched_source" apply --unidiff-zero --check "$NO_SERVICE_PATCH" ||
      die "the no-service patch no longer matches the pinned agent-voice installer"
    git -C "$patched_source" apply --unidiff-zero "$NO_SERVICE_PATCH"
  fi
  printf '%s\n' "$patched_source"
}

install_agent_voice() {
  local install_source="$SOURCE_DIR"

  if [[ "$DRY_RUN" -eq 1 ]]; then
    would apply-voice-overlay "$AGENT_VOICE_OVERLAY"
    if [[ "$SERVICE_MODE" == "launchd" ]]; then
      would patched-agent-voice-install --source-dir verified-source --no-codex-config
    else
      would apply-no-service-patch "$NO_SERVICE_PATCH"
      would patched-agent-voice-install --source-dir verified-source --no-codex-config --no-service
    fi
    return 0
  fi

  [[ -x "$SOURCE_DIR/install.sh" ]] || die "verified source is missing executable install.sh"
  install_source="$(prepare_install_source)"
  # mlx only ships wheels for cp312-cp314; keep uv off newer system Pythons.
  export UV_PYTHON="${UV_PYTHON:-3.13}"
  if [[ "$SERVICE_MODE" == "launchd" ]]; then
    "$install_source/install.sh" --source-dir "$install_source" --no-codex-config
  else
    "$install_source/install.sh" --source-dir "$install_source" --no-codex-config --no-service
  fi
  write_install_manifest
}

# Records what is actually installed. Same keys sync-installed writes (repo,
# branch, commit, dirty, synced_at), which agent-pr-flow reads to flag install
# drift; repo is the pinned source clone, so a different working repo is not
# mistaken for the installed one. installer/overlay say the pinned commit was
# installed with this repo's overlays on top.
write_install_manifest() {
  local manifest="$STATE_DIR/install-manifest.json" temp setup_commit setup_dirty=false
  setup_commit="$(git -C "$SCRIPT_DIR" rev-parse HEAD 2>/dev/null || true)"
  [[ -z "$(git -C "$SCRIPT_DIR" status --porcelain 2>/dev/null)" ]] || setup_dirty=true
  if [[ "$DRY_RUN" -eq 1 ]]; then
    would write "$manifest" "commit=$AGENT_VOICE_COMMIT"
    return 0
  fi
  temp="$(mktemp "$TEMP_ROOT/install-manifest.XXXXXX")"
  jq -n \
    --arg repo "$SOURCE_DIR" \
    --arg commit "$AGENT_VOICE_COMMIT" \
    --arg url "$AGENT_VOICE_REPO_URL" \
    --arg setup "$SCRIPT_DIR" \
    --arg setup_commit "$setup_commit" \
    --argjson setup_dirty "$setup_dirty" \
    --arg voice "$SELECTED_VOICE" \
    --arg mode "$SERVICE_MODE" \
    --arg at "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    '{repo: $repo, branch: "detached", commit: $commit, dirty: false, synced_at: $at,
      remote: $url, installer: "agent-voice-setup",
      overlay: {repo: $setup, commit: $setup_commit, dirty: $setup_dirty},
      default_voice: $voice, service_mode: $mode}' >"$temp"
  backup_path "$manifest"
  mv "$temp" "$manifest"
  chmod 644 "$manifest"
}

install_session_helper() {
  local rendered

  [[ "$SERVICE_MODE" != "launchd" ]] || return 0
  [[ -f "$SESSION_HELPER_SOURCE" ]] || die "missing session helper: $SESSION_HELPER_SOURCE"
  backup_path "$AGENT_VOICE_SESSION"
  backup_path "$AGENT_VOICE_SESSION_BIN"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    would install-session-supervisor "$AGENT_VOICE_SESSION_BIN" "$AGENT_VOICE_SESSION"
    return 0
  fi

  mkdir -p "$STATE_DIR/bin" "$LOCAL_BIN"
  cp "$SESSION_HELPER_SOURCE" "$AGENT_VOICE_SESSION_BIN"
  chmod 755 "$AGENT_VOICE_SESSION_BIN"
  rendered="$(mktemp "$TEMP_ROOT/agent-voice-session-shim.XXXXXX")"
  cat >"$rendered" <<EOF
#!/usr/bin/env bash
# agent-voice-setup-session-supervisor
export AGENT_VOICE_HOME="\${AGENT_VOICE_HOME:-$STATE_DIR}"
exec "$AGENT_VOICE_SESSION_BIN" "\$@"
EOF
  mv "$rendered" "$AGENT_VOICE_SESSION"
  chmod 755 "$AGENT_VOICE_SESSION"
}

download_qwen_model() {
  download_model_snapshot "$QWEN_MODEL_ID" "$QWEN_MODEL_REVISION" "Qwen3-TTS VoiceDesign" "4.2 GB"
}

download_model_snapshot() {
  local model_id="$1" revision="$2" label="$3" size="$4" python snapshot
  python="$STATE_DIR/app/.venv/bin/python"

  if [[ "$DRY_RUN" -eq 1 ]]; then
    would download-hugging-face-snapshot "$model_id@$revision"
    would verify-hugging-face-blob-checksums "$revision"
    return 0
  fi

  [[ -x "$python" ]] || die "agent-voice Python environment was not installed at $python"
  say "Downloading pinned $label model revision (about $size)"
  snapshot="$(
    HF_HOME="$STATE_DIR/model-cache/huggingface" "$python" - "$model_id" "$revision" <<'PY'
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

model_id, revision = sys.argv[1:]
snapshot = Path(snapshot_download(repo_id=model_id, revision=revision)).resolve()
if snapshot.name != revision:
    raise SystemExit(f"unexpected snapshot revision: {snapshot}")
print(snapshot)
PY
  )"

  verify_hugging_face_snapshot "$python" "$snapshot"
  say "Verified $label snapshot $revision"
}

verify_hugging_face_snapshot() {
  local python="$1"
  local snapshot="$2"
  "$python" - "$snapshot" <<'PY'
import hashlib
import re
import sys
from pathlib import Path

snapshot = Path(sys.argv[1])
if not snapshot.is_dir():
    raise SystemExit(f"snapshot does not exist: {snapshot}")


def file_digest(path: Path, algorithm: str, git_blob: bool = False) -> str:
    digest = hashlib.new(algorithm)
    if git_blob:
        digest.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


checked = 0
for entry in sorted(snapshot.rglob("*")):
    if not entry.is_symlink():
        continue
    blob = entry.resolve(strict=True)
    expected = blob.name
    if re.fullmatch(r"[0-9a-f]{64}", expected):
        actual = file_digest(blob, "sha256")
    elif re.fullmatch(r"[0-9a-f]{40}", expected):
        actual = file_digest(blob, "sha1", git_blob=True)
    else:
        raise SystemExit(f"unrecognized Hugging Face blob name: {blob}")
    if actual != expected:
        raise SystemExit(f"checksum mismatch for {entry}: expected {expected}, got {actual}")
    checked += 1

if checked == 0:
    raise SystemExit(f"no content-addressed model blobs found in {snapshot}")
print(f"Verified {checked} content-addressed Hugging Face blobs")
PY
}

backup_path() {
  local target="$1"
  local relative destination
  [[ -e "$target" ]] || return 0

  if [[ "$target" == "$HOME/"* ]]; then
    relative="home/${target#"$HOME/"}"
  else
    relative="external/${target#/}"
  fi
  destination="$BACKUP_DIR/$relative"
  [[ ! -e "$destination" ]] || return 0

  if [[ "$DRY_RUN" -eq 1 ]]; then
    would cp -a "$target" "$destination"
    return 0
  fi
  mkdir -p "$(dirname "$destination")"
  cp -a "$target" "$destination"
}

write_claude_instructions() {
  local begin_count=0 end_count=0 stripped rendered helper speaker original_mode
  helper="$AGENT_SPEAK"
  speaker="${AGENT_VOICE_CLAUDE_SPEAKER:-${AGENT_NAME:-$DEFAULT_AGENT_NAME} here.}"

  if [[ -f "$CLAUDE_INSTRUCTIONS" ]]; then
    begin_count="$(grep -Fxc "$CLAUDE_BLOCK_BEGIN" "$CLAUDE_INSTRUCTIONS" || true)"
    end_count="$(grep -Fxc "$CLAUDE_BLOCK_END" "$CLAUDE_INSTRUCTIONS" || true)"
  fi
  [[ "$begin_count" == "$end_count" && "$begin_count" -le 1 ]] ||
    die "managed Claude voice block markers are unbalanced in $CLAUDE_INSTRUCTIONS"

  backup_path "$CLAUDE_INSTRUCTIONS"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    would update-managed-block "$CLAUDE_INSTRUCTIONS"
    return 0
  fi

  mkdir -p "$CLAUDE_DIR"
  stripped="$(mktemp "$TEMP_ROOT/claude-instructions.XXXXXX")"
  rendered="$(mktemp "$TEMP_ROOT/claude-instructions-rendered.XXXXXX")"
  original_mode="644"
  if [[ -f "$CLAUDE_INSTRUCTIONS" ]]; then
    original_mode="$(file_mode "$CLAUDE_INSTRUCTIONS")" || return 1
    awk -v begin="$CLAUDE_BLOCK_BEGIN" -v end="$CLAUDE_BLOCK_END" '
      $0 == begin { managed = 1; next }
      $0 == end { managed = 0; next }
      !managed { print }
    ' "$CLAUDE_INSTRUCTIONS" >"$stripped"
  fi

  {
    cat "$stripped"
    printf '%s\n' "$CLAUDE_BLOCK_BEGIN"
    cat <<EOF
## Local voice progress protocol

Use \`$helper\` for best-effort spoken progress cues through the local
agent-voice server and the \`$SELECTED_VOICE\` Qwen3-TTS voice. Voice is
operator telemetry, never the task: if speech is offline, continue working.

Every spoken message must begin with \`$speaker\` so the speaker is clear away
from the screen.

Delivery: dry, composed, and clipped. Lead with the result, then stop. At most
one quiet dry observation per cue, only when it sharpens the point. No
cheerleading openers ("Great", "Sure", "Absolutely"), no exclamation marks, and
no restating the task back. Plain words, specific numbers, flat uncertainty when
the facts are missing.

Speak at these moments:

- Before substantive exploration or edits: one sentence with intent and why.
- Before risky, user-visible, long-running, irreversible, external, or expensive
  actions: say the concrete action about to happen.
- Before the final response: give a useful one-to-three-sentence outcome,
  verification, and residual risk or next step. Close on the outcome, with one
  dry line at most, never a pleasantry.

Keep cues concise and specific. Do not narrate tiny read-only commands. Invoke
the helper directly with one quoted message argument; do not wait for playback
or treat a speech failure as a task failure. The helper already detaches and
returns immediately, so run it in the foreground. Never set run_in_background:
a background task completing after the turn ends wakes the session with a
spurious extra turn.

Stand down when a plugin owns speech for the session. If the context carries an
\`[NR-CASEWORK VOICE]\` reminder or an \`NR_CASEWORK_VOICE:\` cue contract, the
session is an nr-casework support case: do not call this helper at all, and
follow that plugin's voice rules instead. Its helper redacts customer data and
its Stop hook already speaks the turn-end cue, so speaking here as well doubles
the closing summary and bypasses that redaction.
EOF
    printf '%s\n' "$CLAUDE_BLOCK_END"
  } >"$rendered"
  mv "$rendered" "$CLAUDE_INSTRUCTIONS"
  chmod "$original_mode" "$CLAUDE_INSTRUCTIONS" || return 1
}

configure_claude_permission() {
  local rule temp_settings
  rule="Bash($AGENT_SPEAK:*)"
  backup_path "$CLAUDE_SETTINGS"

  if [[ "$DRY_RUN" -eq 1 ]]; then
    would add-json-array-value "$CLAUDE_SETTINGS" permissions.allow "$rule"
    return 0
  fi

  mkdir -p "$CLAUDE_DIR"
  if [[ ! -e "$CLAUDE_SETTINGS" ]]; then
    printf '{}\n' >"$CLAUDE_SETTINGS"
  fi
  jq -e 'type == "object"' "$CLAUDE_SETTINGS" >/dev/null ||
    die "$CLAUDE_SETTINGS is not a valid JSON object"
  temp_settings="$(mktemp "$TEMP_ROOT/claude-settings.XXXXXX")"
  jq --arg rule "$rule" '
    .permissions = (.permissions // {})
    | .permissions.allow = (.permissions.allow // [])
    | if (.permissions.allow | index($rule)) == null
      then .permissions.allow += [$rule]
      else .
      end
  ' "$CLAUDE_SETTINGS" >"$temp_settings"
  mv "$temp_settings" "$CLAUDE_SETTINGS"
  chmod 600 "$CLAUDE_SETTINGS"
}

configure_claude_session_hook() {
  local command temp_settings
  command="\"$AGENT_VOICE_SESSION\" start"

  if [[ "$DRY_RUN" -eq 1 ]]; then
    if [[ "$SERVICE_MODE" == "session" ]]; then
      would add-claude-session-start-hook "$command"
    else
      would remove-claude-session-start-hook "$command"
    fi
    return 0
  fi

  temp_settings="$(mktemp "$TEMP_ROOT/claude-session-hook.XXXXXX")"
  jq --arg command "$command" --arg mode "$SERVICE_MODE" '
    .hooks = (.hooks // {})
    | .hooks.SessionStart = (
        [(.hooks.SessionStart // [])[]
          | select(
              ([.hooks[]? | select(.type? == "command") | .command?]
                | index($command)) == null
            )
        ]
      )
    | if $mode == "session"
      then .hooks.SessionStart += [{
        hooks: [{
          type: "command",
          command: $command,
          timeout: 45,
          async: true
        }]
      }]
      else .
      end
  ' "$CLAUDE_SETTINGS" >"$temp_settings" ||
    die "could not merge the SessionStart hook into $CLAUDE_SETTINGS"
  mv "$temp_settings" "$CLAUDE_SETTINGS"
  chmod 600 "$CLAUDE_SETTINGS"
}

# Speaks the startup phrase from a SessionStart hook scoped to the "startup"
# matcher, so resume, clear, and compaction stay quiet and it never depends on
# the model remembering an instruction. Re-running replaces any earlier phrase.
# Other agents often hold the voice lock, so wait up to 10s for it (the helper
# detaches, so the hook still returns at once) instead of dropping the phrase.
configure_claude_startup_hook() {
  local command phrase temp_settings
  phrase="${STARTUP_PHRASE:-}"
  command="AGENT_VOICE_SPEAK_LOCK_WAIT_SECONDS=10 \"$AGENT_SPEAK\" '${phrase//\'/\'\\\'\'}' >/dev/null 2>&1 || true"

  if [[ "$DRY_RUN" -eq 1 ]]; then
    if [[ -n "$phrase" ]]; then
      would add-claude-startup-hook "$command"
    else
      would remove-claude-startup-hook
    fi
    return 0
  fi

  temp_settings="$(mktemp "$TEMP_ROOT/claude-startup-hook.XXXXXX")"
  jq --arg quoted "\"$AGENT_SPEAK\" " --arg bare "$AGENT_SPEAK " --arg command "$command" --arg phrase "$phrase" '
    .hooks = (.hooks // {})
    | .hooks.SessionStart = (
        [(.hooks.SessionStart // [])[]
          | select(
              .matcher? != "startup"
              or (([.hooks[]? | .command? // ""] | map(contains($quoted) or startswith($bare)) | any) | not)
            )
        ]
      )
    | if $phrase != ""
      then .hooks.SessionStart += [{
        matcher: "startup",
        hooks: [{
          type: "command",
          command: $command,
          timeout: 10
        }]
      }]
      else .
      end
  ' "$CLAUDE_SETTINGS" >"$temp_settings" ||
    die "could not merge the startup hook into $CLAUDE_SETTINGS"
  mv "$temp_settings" "$CLAUDE_SETTINGS"
  chmod 600 "$CLAUDE_SETTINGS"
}

configure_claude() {
  if lifeos_enabled; then
    say "LifeOS detected: leaving CLAUDE.md and spoken cues to LifeOS"
    remove_claude_instructions_block
    configure_claude_permission
    configure_claude_session_hook
    STARTUP_PHRASE="" configure_claude_startup_hook
    configure_lifeos
    return 0
  fi
  say "Configuring Claude Code voice timing, helper permission, startup phrase, and server lifecycle"
  write_claude_instructions
  configure_claude_permission
  configure_claude_session_hook
  configure_claude_startup_hook
}

# --- LifeOS mode -------------------------------------------------------------

lifeos_enabled() {
  case "$LIFEOS_MODE" in
    on) return 0 ;;
    off) return 1 ;;
    *) [[ -f "$LIFEOS_LAUNCHER" ]] ;;
  esac
}

require_bun() {
  command -v bun >/dev/null || die "bun is required for LifeOS mode (LifeOS itself needs it)"
}

# Removes an agent-voice block an earlier plain-mode run left in CLAUDE.md;
# LifeOS keeps that file as its routing table.
remove_claude_instructions_block() {
  local stripped original_mode
  [[ -f "$CLAUDE_INSTRUCTIONS" ]] || return 0
  grep -Fxq "$CLAUDE_BLOCK_BEGIN" "$CLAUDE_INSTRUCTIONS" || return 0
  [[ "$(grep -Fxc "$CLAUDE_BLOCK_BEGIN" "$CLAUDE_INSTRUCTIONS")" == "$(grep -Fxc "$CLAUDE_BLOCK_END" "$CLAUDE_INSTRUCTIONS")" ]] ||
    die "managed Claude voice block markers are unbalanced in $CLAUDE_INSTRUCTIONS"
  backup_path "$CLAUDE_INSTRUCTIONS"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    would remove-managed-block "$CLAUDE_INSTRUCTIONS"
    return 0
  fi
  original_mode="$(file_mode "$CLAUDE_INSTRUCTIONS")" || return 1
  stripped="$(mktemp "$TEMP_ROOT/claude-instructions.XXXXXX")"
  awk -v begin="$CLAUDE_BLOCK_BEGIN" -v end="$CLAUDE_BLOCK_END" '
    $0 == begin { managed = 1; next }
    $0 == end { managed = 0; next }
    !managed { print }
  ' "$CLAUDE_INSTRUCTIONS" >"$stripped"
  mv "$stripped" "$CLAUDE_INSTRUCTIONS"
  chmod "$original_mode" "$CLAUDE_INSTRUCTIONS"
}

# Points LifeOS speech at the shim and sets the launcher's catchphrase when one
# was given. Every other key in settings.json is left as it was.
configure_lifeos_settings() {
  local temp_settings
  backup_path "$CLAUDE_SETTINGS"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    would set-json "$CLAUDE_SETTINGS" env.LIFEOS_VOICE_URL "$VOICE_SHIM_URL"
    [[ -z "$STARTUP_PHRASE" ]] ||
      would set-json "$CLAUDE_SETTINGS" daidentity.startupCatchphrase "$STARTUP_PHRASE"
    return 0
  fi
  mkdir -p "$CLAUDE_DIR"
  [[ -e "$CLAUDE_SETTINGS" ]] || printf '{}\n' >"$CLAUDE_SETTINGS"
  jq -e 'type == "object"' "$CLAUDE_SETTINGS" >/dev/null ||
    die "$CLAUDE_SETTINGS is not a valid JSON object"
  temp_settings="$(mktemp "$TEMP_ROOT/claude-lifeos-settings.XXXXXX")"
  jq --arg url "$VOICE_SHIM_URL" --arg phrase "$STARTUP_PHRASE" '
    .env = (.env // {})
    | .env.LIFEOS_VOICE_URL = $url
    | if $phrase != ""
      then .daidentity = ((.daidentity // {}) | .startupCatchphrase = $phrase)
      else .
      end
  ' "$CLAUDE_SETTINGS" >"$temp_settings" ||
    die "could not merge LifeOS voice settings into $CLAUDE_SETTINGS"
  mv "$temp_settings" "$CLAUDE_SETTINGS"
  chmod 600 "$CLAUDE_SETTINGS"
}

render_voice_shim_plist() {
  local bun_path="$1"
  cat <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<!-- Managed by agent-voice-setup (setup.sh --lifeos-only). Edits are replaced. -->
<plist version="1.0">
<dict>
  <key>Label</key><string>$VOICE_SHIM_LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>$bun_path</string>
    <string>$LIFEOS_STATE/voice-shim.ts</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>VOICE_SHIM_PORT</key><string>$VOICE_SHIM_PORT</string>
    <key>AGENT_SPEAK</key><string>$AGENT_SPEAK</string>
    <key>AGENT_VOICE_VOICE</key><string>$SELECTED_VOICE</string>
    <key>VOICE_SHIM_LOG_DIR</key><string>$STATE_DIR/logs</string>
    <key>PATH</key><string>$LOCAL_BIN:$(dirname "$bun_path"):/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>$STATE_DIR/logs/voice-shim.out.log</string>
  <key>StandardErrorPath</key><string>$STATE_DIR/logs/voice-shim.err.log</string>
</dict>
</plist>
EOF
}

# Installs the shim and patch tool from this repo and (re)starts the shim.
install_voice_shim() {
  local bun_path domain rendered
  bun_path="$(command -v bun)"
  domain="gui/$(id -u)"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    would install -m 644 "$LIFEOS_SOURCE/voice-shim.ts" "$LIFEOS_SOURCE/voice-patches.ts" "$LIFEOS_STATE/"
    would write "$VOICE_SHIM_PLIST" "voice=$SELECTED_VOICE"
    would launchctl bootstrap "$domain" "$VOICE_SHIM_PLIST"
    return 0
  fi
  mkdir -p "$LIFEOS_STATE" "$STATE_DIR/logs" "$(dirname "$VOICE_SHIM_PLIST")"
  install -m 644 "$LIFEOS_SOURCE/voice-shim.ts" "$LIFEOS_SOURCE/voice-patches.ts" "$LIFEOS_STATE/"
  rendered="$(mktemp "$TEMP_ROOT/voice-shim-plist.XXXXXX")"
  render_voice_shim_plist "$bun_path" >"$rendered"
  plutil -lint "$rendered" >/dev/null || die "rendered voice shim plist is invalid"
  backup_path "$VOICE_SHIM_PLIST"
  mv "$rendered" "$VOICE_SHIM_PLIST"
  chmod 644 "$VOICE_SHIM_PLIST"
  restart_launchd_job "$domain" "$VOICE_SHIM_LABEL" "$VOICE_SHIM_PLIST"
}

# bootout returns before launchd has finished unloading, and a bootstrap in
# that window fails with "5: Input/output error". Wait for the unload, then
# retry the bootstrap briefly.
restart_launchd_job() {
  local domain="$1" label="$2" plist="$3" attempt
  launchctl bootout "$domain/$label" >/dev/null 2>&1 || true
  for attempt in {1..50}; do
    launchctl print "$domain/$label" >/dev/null 2>&1 || break
    sleep 0.1
  done
  for attempt in {1..5}; do
    launchctl bootstrap "$domain" "$plist" 2>/dev/null && return 0
    sleep 1
  done
  die "could not start $label (launchctl bootstrap $domain $plist)"
}

apply_lifeos_patches() {
  local rel rc=0
  for rel in "${LIFEOS_PATCHED_FILES[@]}"; do
    backup_path "$CLAUDE_DIR/$rel"
  done
  if [[ "$DRY_RUN" -eq 1 ]]; then
    bun "$LIFEOS_SOURCE/voice-patches.ts" apply --root "$CLAUDE_DIR" --dry-run || rc=$?
  else
    bun "$LIFEOS_SOURCE/voice-patches.ts" apply --root "$CLAUDE_DIR" || rc=$?
  fi
  [[ "$rc" -eq 0 ]] ||
    die "some LifeOS voice patches were refused (anchor moved after a LifeOS change); the files named above are untouched, and the rest were applied"
}

configure_lifeos() {
  require_bun
  say "Configuring the LifeOS voice bridge: shim on :$VOICE_SHIM_PORT, settings, and hook patches"
  configure_lifeos_settings
  install_voice_shim
  apply_lifeos_patches
}

lifeos_check() {
  local problems=0 plist_voice=""
  require_bun
  say "LifeOS voice bridge on $CLAUDE_DIR"
  bun "$LIFEOS_SOURCE/voice-patches.ts" check --root "$CLAUDE_DIR" || problems=$((problems + 1))
  if [[ "$(jq -r '.env.LIFEOS_VOICE_URL // ""' "$CLAUDE_SETTINGS" 2>/dev/null)" == "$VOICE_SHIM_URL" ]]; then
    say "  OK          settings.json env.LIFEOS_VOICE_URL = $VOICE_SHIM_URL"
  else
    say "  MISSING     settings.json env.LIFEOS_VOICE_URL (want $VOICE_SHIM_URL)"
    problems=$((problems + 1))
  fi
  if [[ -f "$VOICE_SHIM_PLIST" ]] && grep -Fq "$LIFEOS_STATE/voice-shim.ts" "$VOICE_SHIM_PLIST"; then
    plist_voice="$(plutil -extract EnvironmentVariables.AGENT_VOICE_VOICE raw "$VOICE_SHIM_PLIST" 2>/dev/null || true)"
    say "  OK          $VOICE_SHIM_PLIST (voice: ${plist_voice:-agent-speak default})"
  else
    say "  MISSING     $VOICE_SHIM_PLIST is absent or not managed by agent-voice-setup"
    problems=$((problems + 1))
  fi
  if curl -fsS --max-time 2 "$VOICE_SHIM_URL/health" >/dev/null 2>&1; then
    say "  OK          shim answering on $VOICE_SHIM_URL"
  else
    say "  DOWN        shim not answering on $VOICE_SHIM_URL"
    problems=$((problems + 1))
  fi
  if [[ "$problems" -eq 0 ]]; then
    say "LifeOS voice bridge is intact."
    return 0
  fi
  say "LifeOS voice bridge has $problems problem(s). Repair with: $SCRIPT_DIR/setup.sh --lifeos-only"
  return 1
}

start_selected_service() {
  case "$SERVICE_MODE" in
    launchd)
      return 0
      ;;
    session)
      say "Starting restart-capable user-session voice supervisor"
      if [[ "$DRY_RUN" -eq 1 ]]; then
        would "$AGENT_VOICE_SESSION" start
      else
        "$AGENT_VOICE_SESSION" start
      fi
      ;;
    foreground)
      say "Starting a temporary voice supervisor for the installation test"
      if [[ "$DRY_RUN" -eq 1 ]]; then
        would "$AGENT_VOICE_SESSION" start
      else
        "$AGENT_VOICE_SESSION" start
        FOREGROUND_SERVICE_STARTED=1
      fi
      ;;
  esac
}

stop_temporary_foreground_service() {
  [[ "$SERVICE_MODE" == "foreground" ]] || return 0
  if [[ "$DRY_RUN" -eq 1 ]]; then
    would "$AGENT_VOICE_SESSION" stop
    return 0
  fi
  "$AGENT_VOICE_SESSION" stop
  FOREGROUND_SERVICE_STARTED=0
}

wait_for_json_endpoint() {
  local url="$1"
  local timeout_seconds="$2"
  local attempt
  for ((attempt = 0; attempt < timeout_seconds * 2; attempt++)); do
    if curl -fsS --max-time 2 "$url" | jq -e 'type == "object"' >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.5
  done
  return 1
}

verify_installed_voice_default() {
  local app_dir="$STATE_DIR/app"
  local python="$app_dir/.venv/bin/python"

  [[ -d "$app_dir/agent_voice" ]] ||
    die "installed agent-voice package was not found at $app_dir/agent_voice"
  [[ -x "$python" ]] || die "installed agent-voice Python was not found at $python"

  (
    cd "$app_dir"
    "$python" - "$SELECTED_VOICE" <<'PY'
import sys

from agent_voice.server import RequestPayload, _notify_default_voice

selected = sys.argv[1]
assert RequestPayload(input="voice default check").voice == selected
assert _notify_default_voice() == selected
print(f"Verified installed default voice: {selected}")
PY
  )
}

verify_installed_helper_defaults() {
  local helper

  for helper in "$AGENT_VOICE_SUMMARY_BIN" "$AGENT_SPEAK_BIN"; do
    [[ -x "$helper" ]] || die "installed voice helper was not found at $helper"
    grep -Fq "AGENT_VOICE_VOICE:-$SELECTED_VOICE" "$helper" ||
      die "$(basename "$helper") does not default to $SELECTED_VOICE"
  done
  say "Verified installed helper defaults: $SELECTED_VOICE"
}

run_voice_test() {
  local wav play_args=() health

  if [[ "$DRY_RUN" -eq 1 ]]; then
    would wait-for-health "$VOICE_SERVER_URL/v1/health"
    would "$AGENT_VOICE_SUMMARY" --voice "$SELECTED_VOICE" --output setup-test.wav \
      "Agent voice is installed. Qwen three T T S is running locally."
    would validate-wav setup-test.wav
    return 0
  fi

  wait_for_json_endpoint "$VOICE_SERVER_URL/v1/health" 30 ||
    die "agent-voice did not become reachable at $VOICE_SERVER_URL"
  health="$(curl -fsS --max-time 3 "$VOICE_SERVER_URL/v1/health")"
  jq -e --arg model "$QWEN_MODEL_ID" \
    '.status == "ok" and .muted == false and .tts_model_id == $model and (.voices | sort == ["chesapeake_balanced", "chesapeake_balanced_female", "cool_street_deadpan", "fig_warm_deadpan"])' \
    <<<"$health" >/dev/null || die \
    "agent-voice health is unexpected or muted: $health"

  verify_installed_voice_default
  verify_installed_helper_defaults

  wav="$TEMP_ROOT/agent-voice-setup-test.wav"
  if [[ "$PLAY_TEST" -ne 1 ]]; then
    play_args+=(--no-play)
  fi
  say "Synthesizing a real Qwen3-TTS test clip"
  "$AGENT_VOICE_SUMMARY" \
    --voice "$SELECTED_VOICE" \
    --output "$wav" \
    "${play_args[@]}" \
    "Agent voice is installed. Qwen three T T S is running locally, and ${AGENT_NAME:-$DEFAULT_AGENT_NAME} is ready to speak progress summaries."

  "$STATE_DIR/app/.venv/bin/python" - "$wav" <<'PY'
import sys
import wave
from pathlib import Path

path = Path(sys.argv[1])
with wave.open(str(path), "rb") as audio:
    frames = audio.getnframes()
    rate = audio.getframerate()
    channels = audio.getnchannels()
duration = frames / rate if rate else 0
if path.stat().st_size <= 44 or channels < 1 or not 1.0 <= duration <= 45.0:
    raise SystemExit(
        f"invalid test WAV: bytes={path.stat().st_size}, channels={channels}, duration={duration:.2f}s"
    )
print(f"Validated Qwen test WAV: {duration:.2f}s, {channels} channel(s), {path.stat().st_size} bytes")
PY
}

print_summary() {
  say ""
  if [[ "$DRY_RUN" -eq 1 ]]; then
    say "Dry run passed; no files or services were changed."
    return 0
  fi
  say "Local agent voice setup passed."
  say "Voice server: $VOICE_SERVER_URL"
  say "Model: $QWEN_MODEL_ID@$QWEN_MODEL_REVISION"
  say "Default voice: $SELECTED_VOICE"
  say "Service mode: $SERVICE_MODE"
  case "$SERVICE_MODE" in
    launchd)
      say "Lifecycle: launchd starts at login and restarts the server"
      ;;
    session)
      say "Lifecycle: Claude SessionStart launches $AGENT_VOICE_SESSION start"
      ;;
    foreground)
      say "Lifecycle: run $AGENT_VOICE_SESSION run in a terminal before using voice"
      ;;
  esac
  if lifeos_enabled; then
    say "LifeOS: speech via $VOICE_SHIM_URL ($VOICE_SHIM_LABEL); CLAUDE.md left to LifeOS"
    say "After a LifeOS upgrade: $SCRIPT_DIR/setup.sh --lifeos-only"
  else
    say "Claude instructions: $CLAUDE_INSTRUCTIONS"
  fi
  say "Claude settings: $CLAUDE_SETTINGS"
  say "Backups: $BACKUP_DIR"
}

main() {
  parse_args "$@"
  if [[ "$LIFEOS_CHECK" -eq 1 ]]; then
    lifeos_check
    return
  fi
  if [[ "$LIFEOS_ONLY" -eq 1 ]]; then
    # Post-upgrade repair: no prompts, no agent-voice reinstall, no model download.
    SELECTED_VOICE="${SELECTED_VOICE:-$SETUP_DEFAULT_VOICE}"
  fi
  select_setup_voice
  select_agent_identity
  require_platform
  trap cleanup EXIT
  if [[ "$DRY_RUN" -eq 1 ]]; then
    TEMP_ROOT="${TMPDIR:-/tmp}/agent-voice-setup-dry-run"
  else
    TEMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/agent-voice-setup.XXXXXX")"
  fi

  if [[ "$LIFEOS_ONLY" -eq 1 ]]; then
    [[ -f "$LIFEOS_LAUNCHER" ]] || die "LifeOS not found at $CLAUDE_DIR (no $LIFEOS_LAUNCHER)"
    [[ -x "$AGENT_SPEAK" ]] || die "agent-voice is not installed ($AGENT_SPEAK missing); run setup.sh without --lifeos-only first"
    command -v jq >/dev/null || die "jq is required"
    configure_lifeos
    say "LifeOS voice bridge applied. Backups: $BACKUP_DIR"
    return 0
  fi

  install_dependencies
  clone_agent_voice
  prepare_service_transition
  install_agent_voice
  install_session_helper
  download_qwen_model
  configure_claude
  start_selected_service
  run_voice_test
  stop_temporary_foreground_service
  print_summary
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
