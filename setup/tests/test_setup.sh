#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SETUP="$REPO_ROOT/setup.sh"
SESSION_HELPER="$REPO_ROOT/scripts/agent-voice-session"
# setup/ lives inside agent-voice and installs that checkout: no pin, overlay or patch.
AGENT_VOICE_ROOT="$(cd "$REPO_ROOT/.." && pwd)"

bash -n "$SETUP" "$SESSION_HELPER"
help_output="$("$SETUP" --help)"
grep -Fq -- '--voice NAME' <<<"$help_output"
[[ ! -e "$REPO_ROOT/patches" && ! -e "$REPO_ROOT/overlays" ]]
! grep -Eq 'AGENT_VOICE_COMMIT="[0-9a-f]{40}"|AGENT_VOICE_TREE_SHA256|git clone' "$SETUP"
# Cloning lost a blind listen and is gone: no flag offers it and nothing in setup records or downloads it.
! grep -Eqi -- '--clone|--voice-reference|clone_model|Base-bf16|freeze_selected_voice' "$SETUP"
# The agent-voice server has the one-MLX-thread fix and no cloned voices; its installer takes --no-service natively.
grep -Fq "def _on_mlx_thread(" "$AGENT_VOICE_ROOT/agent_voice/server.py"
! grep -Fq "clone_voice" "$AGENT_VOICE_ROOT/agent_voice/server.py"
grep -Fq "_on_mlx_thread, _generate_transcription_lines" "$AGENT_VOICE_ROOT/agent_voice/server.py"
grep -Fq -- '--no-service)' "$AGENT_VOICE_ROOT/install.sh"
grep -Fq '"cool_street_deadpan": _COOL_STREET_DEADPAN' \
  "$AGENT_VOICE_ROOT/agent_voice/voices.py"
grep -Fq '"fig_warm_deadpan": _FIG_WARM_DEADPAN' \
  "$AGENT_VOICE_ROOT/agent_voice/voices.py"
grep -Fq '"chesapeake_balanced": _CHESAPEAKE_BALANCED' \
  "$AGENT_VOICE_ROOT/agent_voice/voices.py"
grep -Fq '"chesapeake_balanced_female": _CHESAPEAKE_BALANCED_FEMALE' \
  "$AGENT_VOICE_ROOT/agent_voice/voices.py"
CHESAPEAKE_DESIGN="A warm adult male British baritone, friendly and steady, not too formal, like someone who's right there with you. Clear, reassuring, but never stiff." \
CHESAPEAKE_FEMALE_DESIGN="A warm adult female British contralto, friendly and steady, not too formal, like someone who's right there with you. Clear, reassuring, but never stiff. Maintain one consistent speaker identity for the entire output: same timbre, pitch center, age, accent, microphone distance, and vocal texture from sentence to sentence. Emotional swings should change only cadence, pause length, intensity, and emphasis. Do not morph into a different voice, character, register, accent, or age between sentences." \
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH="$AGENT_VOICE_ROOT" python3 -c '
import os

from agent_voice.voices import VOICE_DESIGNS

assert VOICE_DESIGNS["chesapeake_balanced"] == os.environ["CHESAPEAKE_DESIGN"]
assert VOICE_DESIGNS["chesapeake_balanced_female"] == os.environ["CHESAPEAKE_FEMALE_DESIGN"]
'
[[ "$(grep -Ec '^    "[a-z_]+": _[A-Z_]+,$' "$AGENT_VOICE_ROOT/agent_voice/voices.py")" -eq 4 ]]

SETUP_PATH="$SETUP" bash <<'TEST'
set -euo pipefail
source "$SETUP_PATH"

SELECTED_VOICE=""
select_setup_voice >/dev/null
[[ "$SELECTED_VOICE" == "fig_warm_deadpan" ]]

for choice_and_voice in \
  ':fig_warm_deadpan' \
  '1:chesapeake_balanced' \
  '2:chesapeake_balanced_female' \
  '3:cool_street_deadpan' \
  '4:fig_warm_deadpan'
do
  choice="${choice_and_voice%%:*}"
  expected="${choice_and_voice#*:}"
  SELECTED_VOICE=""
  set_selected_voice_from_choice "$choice"
  [[ "$SELECTED_VOICE" == "$expected" ]]
done

for voice in chesapeake_balanced chesapeake_balanced_female cool_street_deadpan fig_warm_deadpan; do
  SELECTED_VOICE="$voice"
  select_setup_voice >/dev/null
  [[ "$SELECTED_VOICE" == "$voice" ]]
done

if (set_selected_voice_from_choice 5 >/dev/null 2>&1); then
  echo "invalid menu choice unexpectedly accepted" >&2
  exit 1
fi

if (SELECTED_VOICE="not_a_voice"; select_setup_voice >/dev/null 2>&1); then
  echo "invalid voice unexpectedly accepted" >&2
  exit 1
fi
TEST

test_root="$(mktemp -d "${TMPDIR:-/tmp}/agent-voice-setup-test.XXXXXX")"
trap 'rm -rf -- "$test_root"' EXIT
mkdir -p "$test_root/home/.claude" "$test_root/tmp" "$test_root/fake-bin"
printf 'existing instructions\n' >"$test_root/home/.claude/CLAUDE.md"
chmod 640 "$test_root/home/.claude/CLAUDE.md"
printf '%s\n' '{"permissions":{"allow":["Read"]},"hooks":{"SessionStart":[{"hooks":[{"type":"command","command":"existing-session-hook"}]}]},"custom":true}' >"$test_root/home/.claude/settings.json"

cat >"$test_root/fake-bin/curl" <<'FAKE_CURL'
#!/usr/bin/env bash
[[ -s "$HOME/.agent-voice/run/session-supervisor.pid" ]]
FAKE_CURL
chmod 755 "$test_root/fake-bin/curl"

cat >"$test_root/fake-bin/stat" <<'FAKE_STAT'
#!/usr/bin/env bash
echo "PATH-shadowed stat must not replace macOS /usr/bin/stat" >&2
exit 97
FAKE_STAT
chmod 755 "$test_root/fake-bin/stat"

HOME="$test_root/home" TMPDIR="$test_root/tmp" SETUP_PATH="$SETUP" \
  PATH="$test_root/fake-bin:$PATH" \
  FAKE_BIN="$test_root/fake-bin" bash <<'TEST'
set -euo pipefail
source "$SETUP_PATH"
TEMP_ROOT="$(mktemp -d "$TMPDIR/functions.XXXXXX")"
trap 'rm -rf -- "$TEMP_ROOT"' EXIT
SERVICE_MODE="session"
SELECTED_VOICE="chesapeake_balanced"

cli_fixture="$TEMP_ROOT/agent-voice"
cat >"$cli_fixture" <<'CLI_FIXTURE'
#!/usr/bin/env bash
Commands:
  status
  configure external
  restore
  configure)
    external-command
    ;;
  restore)
    restore-command
    ;;
CLI_FIXTURE
chmod 755 "$cli_fixture"
strip_agent_voice_configure_command "$cli_fixture"
grep -Fq '  status' "$cli_fixture"
grep -Fq '  restore)' "$cli_fixture"
! grep -Fq 'configure' "$cli_fixture"
! grep -Fq 'external-command' "$cli_fixture"
[[ "$(/usr/bin/stat -f '%Lp' "$cli_fixture")" == "755" ]]

write_claude_instructions
configure_claude_permission
configure_claude_session_hook
first_instructions_hash="$(shasum -a 256 "$CLAUDE_INSTRUCTIONS" | awk '{print $1}')"
first_settings_hash="$(shasum -a 256 "$CLAUDE_SETTINGS" | awk '{print $1}')"
write_claude_instructions
configure_claude_permission
configure_claude_session_hook
second_instructions_hash="$(shasum -a 256 "$CLAUDE_INSTRUCTIONS" | awk '{print $1}')"
second_settings_hash="$(shasum -a 256 "$CLAUDE_SETTINGS" | awk '{print $1}')"

[[ "$first_instructions_hash" == "$second_instructions_hash" ]]
[[ "$first_settings_hash" == "$second_settings_hash" ]]

[[ "$(grep -Fxc "$CLAUDE_BLOCK_BEGIN" "$CLAUDE_INSTRUCTIONS")" -eq 1 ]]
[[ "$(grep -Fxc "$CLAUDE_BLOCK_END" "$CLAUDE_INSTRUCTIONS")" -eq 1 ]]
grep -Fq 'existing instructions' "$CLAUDE_INSTRUCTIONS"
grep -Fq 'chesapeake_balanced' "$CLAUDE_INSTRUCTIONS"
! grep -Fq 'cool_street_deadpan' "$CLAUDE_INSTRUCTIONS"
grep -Fq 'Claude Code here.' "$CLAUDE_INSTRUCTIONS"
grep -Fq 'Delivery: dry, composed, and clipped.' "$CLAUDE_INSTRUCTIONS"
! grep -Fq 'Startup phrase:' "$CLAUDE_INSTRUCTIONS"
grep -Fq 'no exclamation marks' "$CLAUDE_INSTRUCTIONS"
grep -Fq '`[NR-CASEWORK VOICE]` reminder' "$CLAUDE_INSTRUCTIONS"
[[ "$(/usr/bin/stat -f '%Lp' "$CLAUDE_INSTRUCTIONS")" == "640" ]]

AGENT_NAME="Fig"
STARTUP_PHRASE="Alone, code. Synced, the Figment!"
write_claude_instructions
grep -Fq '`Fig here.`' "$CLAUDE_INSTRUCTIONS"
! grep -Fq 'Claude Code here.' "$CLAUDE_INSTRUCTIONS"
! grep -Fq 'Startup phrase:' "$CLAUDE_INSTRUCTIONS"
[[ "$(grep -Fxc "$CLAUDE_BLOCK_BEGIN" "$CLAUDE_INSTRUCTIONS")" -eq 1 ]]

startup_prefix="AGENT_VOICE_SPEAK_LOCK_WAIT_SECONDS=10 \"$AGENT_SPEAK\" "
configure_claude_startup_hook
configure_claude_startup_hook
jq -e --arg prefix "$startup_prefix" '
  [.hooks.SessionStart[] | select(.matcher == "startup")] as $s
  | ($s | length) == 1
  and ($s[0].hooks[0].command | startswith($prefix))
  and ($s[0].hooks[0].command | contains("Alone, code. Synced, the Figment!"))
  and ($s[0].hooks[0].command | endswith("|| true"))
  and ([.hooks.SessionStart[].hooks[] | select(.command == "existing-session-hook")] | length == 1)
' "$CLAUDE_SETTINGS" >/dev/null
STARTUP_PHRASE="It's alive"
configure_claude_startup_hook
jq -e '
  [.hooks.SessionStart[] | select(.matcher == "startup")] as $s
  | ($s | length) == 1
  and ($s[0].hooks[0].command | contains("'"'"'It'"'"'\\'"'"''"'"'s alive'"'"'"))
' "$CLAUDE_SETTINGS" >/dev/null
STARTUP_PHRASE=""
configure_claude_startup_hook
jq -e '
  ([.hooks.SessionStart[] | select(.matcher == "startup")] | length) == 0
  and ([.hooks.SessionStart[].hooks[] | select(.command == "existing-session-hook")] | length == 1)
' "$CLAUDE_SETTINGS" >/dev/null

AGENT_NAME=""
write_claude_instructions
grep -Fq 'Claude Code here.' "$CLAUDE_INSTRUCTIONS"
! grep -Fq 'Startup phrase:' "$CLAUDE_INSTRUCTIONS"

rule="Bash($AGENT_SPEAK:*)"
session_command="\"$AGENT_VOICE_SESSION\" start"
jq -e --arg rule "$rule" --arg command "$session_command" '
  .custom == true
  and (.permissions.allow | index("Read") != null)
  and ([.permissions.allow[] | select(. == $rule)] | length == 1)
  and ([.hooks.SessionStart[].hooks[] | select(.command == "existing-session-hook")] | length == 1)
  and ([.hooks.SessionStart[].hooks[] | select(.command == $command and .async == true)] | length == 1)
' "$CLAUDE_SETTINGS" >/dev/null

SERVICE_MODE="foreground"
configure_claude_session_hook
jq -e --arg command "$session_command" '
  ([.hooks.SessionStart[].hooks[] | select(.command == "existing-session-hook")] | length == 1)
  and ([.hooks.SessionStart[].hooks[] | select(.command == $command)] | length == 0)
' "$CLAUDE_SETTINGS" >/dev/null

find "$STATE_DIR/backups" -type f -name CLAUDE.md | grep -q .
find "$STATE_DIR/backups" -type f -name settings.json | grep -q .
grep -Fxq 'existing instructions' "$(find "$STATE_DIR/backups" -type f -name CLAUDE.md | head -n 1)"
jq -e '.custom == true and .permissions.allow == ["Read"] and .hooks.SessionStart[0].hooks[0].command == "existing-session-hook"' \
  "$(find "$STATE_DIR/backups" -type f -name settings.json | head -n 1)" >/dev/null

mkdir -p "$STATE_DIR/app/.venv/bin" "$STATE_DIR/bin"
mkdir -p "$STATE_DIR/app/agent_voice"
cat >"$STATE_DIR/app/.venv/bin/python" <<'FAKE_VERIFY_PYTHON'
#!/usr/bin/env bash
set -euo pipefail
[[ -d agent_voice ]]
[[ "$1" == "-" ]]
[[ "$2" == "chesapeake_balanced_female" ]]
payload="$(cat)"
grep -Fq 'from agent_voice.server import RequestPayload, _notify_default_voice' <<<"$payload"
grep -Fq 'assert _notify_default_voice() == selected' <<<"$payload"
FAKE_VERIFY_PYTHON
chmod 755 "$STATE_DIR/app/.venv/bin/python"
SELECTED_VOICE="chesapeake_balanced_female"
verify_installed_voice_default

mkdir -p "$LOCAL_BIN"
printf '%s\n' '#!/usr/bin/env bash' 'exec backing-helper "$@"' >"$AGENT_VOICE_SUMMARY"
printf '%s\n' '#!/usr/bin/env bash' 'exec backing-helper "$@"' >"$AGENT_SPEAK"
printf '%s\n' '#!/usr/bin/env bash' 'voice="${AGENT_VOICE_VOICE:-chesapeake_balanced_female}"' \
  >"$AGENT_VOICE_SUMMARY_BIN"
printf '%s\n' '#!/usr/bin/env bash' 'voice="${AGENT_VOICE_VOICE:-chesapeake_balanced_female}"' \
  >"$AGENT_SPEAK_BIN"
chmod 755 "$AGENT_VOICE_SUMMARY" "$AGENT_SPEAK" "$AGENT_VOICE_SUMMARY_BIN" "$AGENT_SPEAK_BIN"
verify_installed_helper_defaults >/dev/null

cp "$SESSION_HELPER_SOURCE" "$AGENT_VOICE_SESSION_BIN"
chmod 755 "$AGENT_VOICE_SESSION_BIN"
cat >"$STATE_DIR/app/.venv/bin/python" <<'FAKE_PYTHON'
#!/usr/bin/env bash
mkdir -p "$HOME/.agent-voice/run"
printf '%s\n' "$$" >"$HOME/.agent-voice/run/fake-server.pid"
exec /bin/sleep 300
FAKE_PYTHON
chmod 755 "$STATE_DIR/app/.venv/bin/python"

PATH="$FAKE_BIN:$PATH" "$AGENT_VOICE_SESSION_BIN" start >/dev/null
status_output="$(PATH="$FAKE_BIN:$PATH" "$AGENT_VOICE_SESSION_BIN" status)"
grep -Fq 'session supervisor: running' <<<"$status_output"
supervisor_pid="$(cat "$STATE_DIR/run/session-supervisor.pid")"
kill -0 "$supervisor_pid"
for _ in {1..20}; do
  [[ -s "$STATE_DIR/run/fake-server.pid" ]] && break
  sleep 0.1
done
first_server_pid="$(cat "$STATE_DIR/run/fake-server.pid")"
kill "$first_server_pid"
for _ in {1..50}; do
  restarted_server_pid="$(cat "$STATE_DIR/run/fake-server.pid" 2>/dev/null || true)"
  if [[ -n "$restarted_server_pid" && "$restarted_server_pid" != "$first_server_pid" ]] && \
    kill -0 "$restarted_server_pid" 2>/dev/null; then
    break
  fi
  sleep 0.1
done
[[ "$restarted_server_pid" != "$first_server_pid" ]]
kill -0 "$restarted_server_pid"
PATH="$FAKE_BIN:$PATH" "$AGENT_VOICE_SESSION_BIN" stop >/dev/null
! kill -0 "$supervisor_pid" 2>/dev/null
[[ ! -e "$STATE_DIR/run/session-supervisor.pid" ]]
TEST

( cd "$REPO_ROOT/lifeos" && bun test >/dev/null 2>&1 ) || { echo "lifeos bun tests failed" >&2; exit 1; }
( cd "$REPO_ROOT/audition" && bun test >/dev/null 2>&1 ) || { echo "audition bun tests failed" >&2; exit 1; }

# LifeOS mode: detection, CLAUDE.md left to LifeOS, settings merge, shim
# install, patches, and the read-only check. launchctl is faked.
lifeos_root="$(mktemp -d "${TMPDIR:-/tmp}/agent-voice-setup-lifeos.XXXXXX")"
trap 'rm -rf -- "$test_root" "$lifeos_root"' EXIT
mkdir -p "$lifeos_root/home/.claude/LIFEOS/TOOLS" "$lifeos_root/home/.claude/LIFEOS/PULSE" \
  "$lifeos_root/home/.claude/hooks/handlers" "$lifeos_root/home/.local/bin" "$lifeos_root/tmp" "$lifeos_root/fake-bin"
C="$lifeos_root/home/.claude"
printf '%s\n' 'import { PULSE_BASE } from "../PULSE/endpoint";' 'async function notifyVoice(message: string) {' '  // Fire and forget' '}' >"$C/LIFEOS/TOOLS/lifeos.ts"
printf '%s\n' 'export const PULSE_BASE = process.env.PULSE_URL ?? "http://127.0.0.1:31337"' >"$C/LIFEOS/PULSE/endpoint.ts"
printf '%s\n' "import { PULSE_BASE } from '../LIFEOS/PULSE/endpoint';" 'fetch(`${PULSE_BASE}/notify`)' >"$C/hooks/PromptProcessing.hook.ts"
printf '%s\n' "import { PULSE_BASE } from '../LIFEOS/PULSE/endpoint';" 'postIntentVoice(PULSE_BASE, m)' >"$C/hooks/EventLogger.hook.ts"
printf '%s\n' "import { PULSE_BASE } from '../../LIFEOS/PULSE/endpoint';" 'fetch(`${PULSE_BASE}/notify`)' >"$C/hooks/handlers/VoiceNotification.ts"
printf '%s\n' 'import { PULSE_BASE } from "../LIFEOS/PULSE/endpoint";' 'fetch(`${PULSE_BASE}/voice/stop`)' >"$C/hooks/VoiceMode.hook.ts"
printf '%s\n' '# LifeOS routing table' '<!-- agent-voice-setup:claude-begin -->' 'old voice block' '<!-- agent-voice-setup:claude-end -->' >"$C/CLAUDE.md"
printf '%s\n' '{"env":{"KEEP":"1"},"daidentity":{"name":"Fig","startupCatchphrase":"old"},"hooks":{"SessionStart":[{"matcher":"startup","hooks":[{"type":"command","command":"AGENT_VOICE_SPEAK_LOCK_WAIT_SECONDS=10 \"'"$lifeos_root"'/home/.local/bin/agent-speak\" '"'"'hi'"'"' >/dev/null 2>&1 || true"}]}]}}' >"$C/settings.json"
printf '%s\n' '#!/usr/bin/env bash' 'exit 0' >"$lifeos_root/home/.local/bin/agent-speak"
printf '%s\n' '#!/usr/bin/env bash' 'printf "%s\n" "$*" >>"$LAUNCHCTL_LOG"' >"$lifeos_root/fake-bin/launchctl"
chmod 755 "$lifeos_root/home/.local/bin/agent-speak" "$lifeos_root/fake-bin/launchctl"

HOME="$lifeos_root/home" TMPDIR="$lifeos_root/tmp" SETUP_PATH="$SETUP" \
  PATH="$lifeos_root/fake-bin:$PATH" LAUNCHCTL_LOG="$lifeos_root/launchctl.log" bash <<'TEST'
set -euo pipefail
source "$SETUP_PATH"
TEMP_ROOT="$(mktemp -d "$TMPDIR/functions.XXXXXX")"
lifeos_enabled
LIFEOS_MODE="off"; ! lifeos_enabled
LIFEOS_MODE="auto"
SELECTED_VOICE="fig_warm_deadpan"
STARTUP_PHRASE="Alone, code. Synced, the Figment!"
configure_claude >/dev/null

# CLAUDE.md belongs to LifeOS: the old block is gone, the rest is kept.
grep -Fxq '# LifeOS routing table' "$CLAUDE_INSTRUCTIONS"
! grep -Fq 'agent-voice-setup:claude-begin' "$CLAUDE_INSTRUCTIONS"
# settings: shim URL and catchphrase set, plain-mode startup hook removed, other keys kept.
jq -e '
  .env.KEEP == "1" and .env.LIFEOS_VOICE_URL == "http://127.0.0.1:31339"
  and .daidentity.name == "Fig" and .daidentity.startupCatchphrase == "Alone, code. Synced, the Figment!"
  and ([.hooks.SessionStart[]? | select(.matcher == "startup")] | length) == 0
' "$CLAUDE_SETTINGS" >/dev/null
# shim installed and its plist carries the selected voice.
[[ -f "$LIFEOS_STATE/voice-shim.ts" && -f "$LIFEOS_STATE/voice-patches.ts" ]]
[[ "$(plutil -extract EnvironmentVariables.AGENT_VOICE_VOICE raw "$VOICE_SHIM_PLIST")" == "fig_warm_deadpan" ]]
[[ "$(plutil -extract ProgramArguments.1 raw "$VOICE_SHIM_PLIST")" == "$LIFEOS_STATE/voice-shim.ts" ]]
grep -Fq "bootstrap gui/$(id -u) $VOICE_SHIM_PLIST" "$LAUNCHCTL_LOG"
# patches applied and registered.
grep -Fq 'import { PULSE_BASE, VOICE_BASE } from "../LIFEOS/PULSE/endpoint";' "$CLAUDE_DIR/hooks/VoiceMode.hook.ts"
grep -Fq 'export const VOICE_BASE' "$CLAUDE_DIR/LIFEOS/PULSE/endpoint.ts"
jq -e '[.patches[].id] | index("voice-split:lifeos-greeting") != null and index("voice-split:env") != null' \
  "$CLAUDE_DIR/LIFEOS/USER/CONFIG/LocalPatches.json" >/dev/null
find "$STATE_DIR/backups" -type f -name VoiceMode.hook.ts | grep -q .

# Re-running is a no-op; an empty phrase keeps the current catchphrase.
before="$(cat "$CLAUDE_DIR/hooks/VoiceMode.hook.ts" "$CLAUDE_SETTINGS" | shasum -a 256)"
STARTUP_PHRASE=""
configure_claude >/dev/null
after="$(cat "$CLAUDE_DIR/hooks/VoiceMode.hook.ts" "$CLAUDE_SETTINGS" | shasum -a 256)"
[[ "$before" == "$after" ]]

# A LifeOS change that moves an anchor is refused, named, and left untouched.
printf '%s\n' 'import { PULSE_BASE } from "../LIFEOS/PULSE/endpoint";' 'fetch(`${PULSE_BASE}/voice/halt`)' >"$CLAUDE_DIR/hooks/VoiceMode.hook.ts"
if out="$(apply_lifeos_patches 2>&1)"; then echo "moved anchor unexpectedly accepted" >&2; exit 1; fi
grep -Fq 'REFUSED     voice-split:VoiceMode' <<<"$out"
! grep -Fq 'VOICE_BASE' "$CLAUDE_DIR/hooks/VoiceMode.hook.ts"

# The check reports the regression and changes nothing.
if lifeos_check >/dev/null 2>&1; then echo "check passed a regressed bridge" >&2; exit 1; fi
! grep -Fq 'VOICE_BASE' "$CLAUDE_DIR/hooks/VoiceMode.hook.ts"
# Put the upstream file back so the end-to-end dry run below sees a clean LifeOS.
printf '%s\n' 'import { PULSE_BASE } from "../LIFEOS/PULSE/endpoint";' 'fetch(`${PULSE_BASE}/voice/stop`)' >"$CLAUDE_DIR/hooks/VoiceMode.hook.ts"
TEST

# The install manifest keeps the keys agent-pr-flow reads and names the real install.
HOME="$lifeos_root/home" TMPDIR="$lifeos_root/tmp" SETUP_PATH="$SETUP" bash <<'TEST'
set -euo pipefail
source "$SETUP_PATH"
TEMP_ROOT="$(mktemp -d "$TMPDIR/manifest.XXXXXX")"
mkdir -p "$STATE_DIR"
printf '{"repo":"/old/agent-voice","commit":"38dc656"}\n' >"$STATE_DIR/install-manifest.json"
SELECTED_VOICE="fig_warm_deadpan"; SERVICE_MODE="launchd"
check_agent_voice_source >/dev/null
write_install_manifest
jq -e --arg repo "$SOURCE_DIR" --arg commit "$AGENT_VOICE_COMMIT" '
  .repo == $repo and (.commit | length) == 40 and .commit == $commit
  and (.dirty | type) == "boolean" and (.branch | length) > 0
  and (.synced_at | test("^20[0-9]{2}-")) and .installer == "agent-voice-setup"
  and (has("overlay") | not) and .default_voice == "fig_warm_deadpan"
' "$STATE_DIR/install-manifest.json" >/dev/null
find "$STATE_DIR/backups" -type f -name install-manifest.json | grep -q .
TEST

# Plain mode on a LifeOS machine when forced, and --lifeos-only dry run end to end.
HOME="$lifeos_root/home" TMPDIR="$lifeos_root/tmp" PATH="$lifeos_root/fake-bin:$PATH" \
  LAUNCHCTL_LOG="$lifeos_root/launchctl.log" "$SETUP" --lifeos-only --dry-run --startup-phrase 'Hi.' >"$lifeos_root/dry.out"
grep -Fq 'set-json' "$lifeos_root/dry.out"
grep -Fq 'daidentity.startupCatchphrase Hi.' "$lifeos_root/dry.out"
! grep -Eq 'git clone|install.sh|huggingface' "$lifeos_root/dry.out"

# Review fixes (PR #27): sibling hooks survive, snapshots reject unverified files, dry runs use a private temp dir.
review_root="$(mktemp -d)"
REVIEW_ROOT="$review_root" SETUP_PATH="$SETUP" bash <<'TEST'
set -euo pipefail
source "$SETUP_PATH"
TEMP_ROOT="$REVIEW_ROOT"; DRY_RUN=0
CLAUDE_SETTINGS="$REVIEW_ROOT/settings.json"
mine="\"$AGENT_VOICE_SESSION\" start"
jq -n --arg mine "$mine" '{hooks: {SessionStart: [{hooks: [{type: "command", command: $mine}, {type: "command", command: "other-tool start"}]}]}}' >"$CLAUDE_SETTINGS"
SERVICE_MODE="launchd"; configure_claude_session_hook
jq -e '.hooks.SessionStart == [{hooks: [{type: "command", command: "other-tool start"}]}]' "$CLAUDE_SETTINGS" >/dev/null
mine="AGENT_VOICE_SPEAK_LOCK_WAIT_SECONDS=10 \"$AGENT_SPEAK\" 'old' >/dev/null 2>&1 || true"
user="\"$AGENT_SPEAK\" 'my own greeting'"
jq -n --arg mine "$mine" --arg user "$user" '{hooks: {SessionStart: [{matcher: "startup", hooks: [{type: "command", command: $mine}, {type: "command", command: $user}, {type: "command", command: "keep-me"}]}]}}' >"$CLAUDE_SETTINGS"
STARTUP_PHRASE=""; configure_claude_startup_hook
jq -e --arg user "$user" '.hooks.SessionStart == [{matcher: "startup", hooks: [{type: "command", command: $user}, {type: "command", command: "keep-me"}]}]' "$CLAUDE_SETTINGS" >/dev/null
snap="$REVIEW_ROOT/snapshot"; mkdir -p "$snap"; printf x >"$snap/model.safetensors"
if verify_hugging_face_snapshot python3 "$snap" 2>/dev/null; then echo "regular snapshot file accepted" >&2; exit 1; fi
SERVICE_MODE="session"; cp "$CLAUDE_SETTINGS" "$REVIEW_ROOT/before.json"
grep -Fq "LifeOS voice bridge skipped" <<<"$(configure_lifeos)"
cmp -s "$CLAUDE_SETTINGS" "$REVIEW_ROOT/before.json"
TEST
rm -rf "$review_root"
! grep -Fq 'agent-voice-setup-dry-run' "$SETUP"
grep -Fq 'archive --format=tar "$AGENT_VOICE_COMMIT"' "$SETUP"

printf 'setup tests passed\n'
