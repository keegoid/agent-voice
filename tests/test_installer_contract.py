from __future__ import annotations

import json
import os
import plistlib
from pathlib import Path

from tests.helpers.public_contract import (
    installed_command,
    make_fake_bin,
    require_installer,
    run_command_from_temp_path,
    run_with_home,
    tree_snapshot,
)


def test_installer_dry_run_does_not_modify_existing_user_files(tmp_path: Path) -> None:
    installer = require_installer()
    home = tmp_path / "home"
    agents = home / ".codex" / "AGENTS.md"
    shim = home / ".local" / "bin" / "agent-speak"
    legacy_name = "codex" + "-tts"
    legacy_app = home / f".{legacy_name}" / "app"
    legacy_bin = home / f".{legacy_name}" / "bin"
    legacy_plist = home / "Library" / "LaunchAgents" / f"com.keegoid.{legacy_name}.plist"
    legacy_shim = home / ".local" / "bin" / ("codex" + "-speak")
    agents.parent.mkdir(parents=True)
    shim.parent.mkdir(parents=True)
    legacy_app.mkdir(parents=True)
    legacy_bin.mkdir(parents=True)
    legacy_plist.parent.mkdir(parents=True)
    agents.write_text("operator notes\n", encoding="utf-8")
    shim.write_text("#!/bin/sh\necho existing\n", encoding="utf-8")
    (legacy_app / "server.py").write_text("legacy app\n", encoding="utf-8")
    (legacy_bin / "runner").write_text("legacy bin\n", encoding="utf-8")
    legacy_plist.write_text("legacy plist\n", encoding="utf-8")
    legacy_shim.write_text(f"#!/usr/bin/env bash\n# {legacy_name}-managed-shim\n", encoding="utf-8")
    before = tree_snapshot(home)

    result = run_with_home([str(installer), "--dry-run"], tmp_path, input_text="y\n")

    assert result.returncode == 0, result.stderr
    assert tree_snapshot(home) == before
    assert "dry" in (result.stdout + result.stderr).lower()


def test_installer_backs_up_agents_before_restore(tmp_path: Path) -> None:
    installer = require_installer()
    home = tmp_path / "home"
    fake_bin = tmp_path / "fake-bin"
    make_fake_bin(fake_bin, "launchctl", "#!/bin/sh\nexit 0\n")
    agents = home / ".codex" / "AGENTS.md"
    agents.parent.mkdir(parents=True)
    agents.write_text("original codex config\n", encoding="utf-8")

    install = run_with_home(
        [str(installer)],
        tmp_path,
        input_text="y\n",
        extra_env={"PATH": f"{fake_bin}:{home / '.local' / 'bin'}:{getattr(os, 'environ').get('PATH', '')}"},
        timeout=20,
    )

    assert install.returncode == 0, install.stderr
    backups = sorted((home / ".agent-voice" / "backups").glob("*"))
    assert backups, "installer must create a timestamped backup set before editing"
    assert any(path.name == "AGENTS.md" and path.read_text(encoding="utf-8") == "original codex config\n" for path in backups[0].rglob("*"))

    command = installed_command(tmp_path, "agent-voice")
    if not command.exists():
        return
    restore = run_command_from_temp_path(tmp_path, [str(command), "restore"], timeout=20)
    assert restore.returncode == 0, restore.stderr
    assert agents.read_text(encoding="utf-8") == "original codex config\n"
    assert backups[0].exists(), "restore must not delete backup sets"


def test_installer_no_codex_config_skips_interactive_prompt(tmp_path: Path) -> None:
    installer = require_installer()
    home = tmp_path / "home"
    fake_bin = tmp_path / "fake-bin"
    make_fake_bin(fake_bin, "launchctl", "#!/bin/sh\nexit 0\n")

    result = run_with_home(
        [str(installer), "--no-codex-config"],
        tmp_path,
        extra_env={"PATH": f"{fake_bin}:{home / '.local' / 'bin'}:{getattr(os, 'environ').get('PATH', '')}"},
        timeout=20,
    )

    assert result.returncode == 0, result.stderr
    assert "Skipped Codex config update" in result.stdout
    assert not (home / ".codex" / "AGENTS.md").exists()


def test_installer_honors_agent_voice_home(tmp_path: Path) -> None:
    installer = require_installer()
    home = tmp_path / "home"
    state = tmp_path / "custom-agent-voice"
    fake_bin = tmp_path / "fake-bin"
    make_fake_bin(fake_bin, "launchctl", "#!/bin/sh\nexit 0\n")

    result = run_with_home(
        [str(installer), "--no-codex-config"],
        tmp_path,
        extra_env={
            "AGENT_VOICE_HOME": str(state),
            "PATH": f"{fake_bin}:{home / '.local' / 'bin'}:{getattr(os, 'environ').get('PATH', '')}",
        },
        timeout=20,
    )

    assert result.returncode == 0, result.stderr
    assert (state / "app" / "agent_voice").is_dir()
    assert (state / "bin" / "agent-voice").is_file()
    assert not (home / ".agent-voice" / "app").exists()


def test_installer_sets_short_uvicorn_graceful_shutdown(tmp_path: Path) -> None:
    installer = require_installer()
    home = tmp_path / "home"
    fake_bin = tmp_path / "fake-bin"
    make_fake_bin(fake_bin, "launchctl", "#!/bin/sh\nexit 0\n")

    result = run_with_home(
        [str(installer), "--no-codex-config"],
        tmp_path,
        extra_env={"PATH": f"{fake_bin}:{home / '.local' / 'bin'}:{getattr(os, 'environ').get('PATH', '')}"},
        timeout=20,
    )

    assert result.returncode == 0, result.stderr
    plist_path = home / "Library" / "LaunchAgents" / "com.keegoid.agent-voice.plist"
    plist = plistlib.loads(plist_path.read_bytes())
    args = plist["ProgramArguments"]
    assert args[args.index("--timeout-graceful-shutdown") + 1] == "2"


def test_installer_seeds_default_pronunciations_when_missing(tmp_path: Path) -> None:
    installer = require_installer()
    home = tmp_path / "home"

    result = run_with_home([str(installer), "--no-codex-config"], tmp_path, timeout=20)

    assert result.returncode == 0, result.stderr
    pronunciations = home / ".agent-voice" / "pronunciations.json"
    payload = json.loads(pronunciations.read_text(encoding="utf-8"))
    replacements = {item["term"]: item["phonetic"] for item in payload["replacements"]}
    assert replacements["PAI"] == "pie"
    assert replacements["ISC"] == "I S C"


def test_installer_preserves_existing_pronunciations(tmp_path: Path) -> None:
    installer = require_installer()
    home = tmp_path / "home"
    pronunciations = home / ".agent-voice" / "pronunciations.json"
    pronunciations.parent.mkdir(parents=True)
    existing = {
        "replacements": [
            {
                "term": "LocalOnly",
                "phonetic": "local only",
                "note": "operator-specific pronunciation",
            }
        ]
    }
    pronunciations.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")

    result = run_with_home([str(installer), "--no-codex-config"], tmp_path, timeout=20)

    assert result.returncode == 0, result.stderr
    assert json.loads(pronunciations.read_text(encoding="utf-8")) == existing


def test_end_to_end_install_disables_existing_local_server_py(tmp_path: Path) -> None:
    installer = require_installer()
    home = tmp_path / "home"
    fake_bin = tmp_path / "fake-bin"
    make_fake_bin(fake_bin, "launchctl", "#!/bin/sh\nexit 0\n")
    stale_server = home / ".agent-voice" / "server.py"
    stale_server.parent.mkdir(parents=True)
    stale_server.write_text("raise SystemExit('stale local server')\n", encoding="utf-8")

    result = run_with_home(
        [str(installer)],
        tmp_path,
        input_text="n\n",
        extra_env={"PATH": f"{fake_bin}:{home / '.local' / 'bin'}:{getattr(os, 'environ').get('PATH', '')}"},
        timeout=20,
    )

    assert result.returncode == 0, result.stderr
    assert not stale_server.exists() or "stale local server" not in stale_server.read_text(encoding="utf-8")
    backup_root = home / ".agent-voice" / "backups"
    assert any(path.name == "server.py" for path in backup_root.rglob("*"))


def test_uninstall_restores_preexisting_command_shim(tmp_path: Path) -> None:
    installer = require_installer()
    home = tmp_path / "home"
    fake_bin = tmp_path / "fake-bin"
    make_fake_bin(fake_bin, "launchctl", "#!/bin/sh\nexit 0\n")
    original = home / ".local" / "bin" / "agent-speak"
    original.parent.mkdir(parents=True)
    original.write_text("#!/bin/sh\necho original speaker\n", encoding="utf-8")
    original.chmod(0o755)

    install = run_with_home(
        [str(installer)],
        tmp_path,
        input_text="n\n",
        extra_env={"PATH": f"{fake_bin}:{home / '.local' / 'bin'}:{getattr(os, 'environ').get('PATH', '')}"},
        timeout=20,
    )

    assert install.returncode == 0, install.stderr
    assert "original speaker" not in original.read_text(encoding="utf-8")

    reinstall = run_with_home(
        [str(installer)],
        tmp_path,
        input_text="n\n",
        extra_env={"PATH": f"{fake_bin}:{home / '.local' / 'bin'}:{getattr(os, 'environ').get('PATH', '')}"},
        timeout=20,
    )

    assert reinstall.returncode == 0, reinstall.stderr

    command = installed_command(tmp_path, "agent-voice")
    uninstall = run_with_home(
        [str(command), "uninstall"],
        tmp_path,
        extra_env={"PATH": f"{fake_bin}:{home / '.local' / 'bin'}:{getattr(os, 'environ').get('PATH', '')}"},
        timeout=20,
    )

    assert uninstall.returncode == 0, uninstall.stderr
    assert original.read_text(encoding="utf-8") == "#!/bin/sh\necho original speaker\n"


def test_uninstall_does_not_restore_managed_shim_when_no_original_exists(tmp_path: Path) -> None:
    installer = require_installer()
    home = tmp_path / "home"
    fake_bin = tmp_path / "fake-bin"
    make_fake_bin(fake_bin, "launchctl", "#!/bin/sh\nexit 0\n")
    env = {"PATH": f"{fake_bin}:{home / '.local' / 'bin'}:{getattr(os, 'environ').get('PATH', '')}"}

    first = run_with_home([str(installer)], tmp_path, input_text="n\n", extra_env=env, timeout=20)
    assert first.returncode == 0, first.stderr

    second = run_with_home([str(installer)], tmp_path, input_text="n\n", extra_env=env, timeout=20)
    assert second.returncode == 0, second.stderr

    command = installed_command(tmp_path, "agent-voice")
    uninstall = run_with_home([str(command), "uninstall"], tmp_path, extra_env=env, timeout=20)

    assert uninstall.returncode == 0, uninstall.stderr
    assert not installed_command(tmp_path, "agent-speak").exists()


def test_install_removes_prior_managed_legacy_artifacts(tmp_path: Path) -> None:
    installer = require_installer()
    home = tmp_path / "home"
    fake_bin = tmp_path / "fake-bin"
    make_fake_bin(fake_bin, "launchctl", "#!/bin/sh\nexit 0\n")
    env = {"PATH": f"{fake_bin}:{home / '.local' / 'bin'}:{getattr(os, 'environ').get('PATH', '')}"}
    legacy_name = "codex" + "-tts"
    legacy_state = home / f".{legacy_name}"
    legacy_app = legacy_state / "app"
    legacy_bin = legacy_state / "bin"
    legacy_cache = legacy_state / "model-cache" / "voice.bin"
    legacy_plist = home / "Library" / "LaunchAgents" / f"com.keegoid.{legacy_name}.plist"
    legacy_app.mkdir(parents=True)
    legacy_bin.mkdir(parents=True)
    legacy_cache.parent.mkdir(parents=True)
    legacy_cache.write_text("cache\n", encoding="utf-8")
    legacy_plist.parent.mkdir(parents=True, exist_ok=True)
    legacy_plist.write_text("legacy plist\n", encoding="utf-8")
    for shim_name in (legacy_name, "codex" + "-speak", "codex" + "-voice-summary"):
        shim = home / ".local" / "bin" / shim_name
        shim.parent.mkdir(parents=True, exist_ok=True)
        shim.write_text("#!/usr/bin/env bash\n# agent-voice-managed-shim\n", encoding="utf-8")
        shim.chmod(0o755)

    result = run_with_home([str(installer)], tmp_path, input_text="n\n", extra_env=env, timeout=20)

    assert result.returncode == 0, result.stderr
    assert not legacy_app.exists()
    assert not legacy_bin.exists()
    assert legacy_cache.read_text(encoding="utf-8") == "cache\n"
    assert not legacy_plist.exists()
    assert not installed_command(tmp_path, legacy_name).exists()
    assert not installed_command(tmp_path, "codex" + "-speak").exists()
    assert not installed_command(tmp_path, "codex" + "-voice-summary").exists()


def test_uninstall_preserves_legacy_cache_without_destroy_caches(tmp_path: Path) -> None:
    installer = require_installer()
    home = tmp_path / "home"
    fake_bin = tmp_path / "fake-bin"
    make_fake_bin(fake_bin, "launchctl", "#!/bin/sh\nexit 0\n")
    env = {"PATH": f"{fake_bin}:{home / '.local' / 'bin'}:{getattr(os, 'environ').get('PATH', '')}"}

    install = run_with_home([str(installer)], tmp_path, input_text="n\n", extra_env=env, timeout=20)
    assert install.returncode == 0, install.stderr

    legacy_name = "codex" + "-tts"
    legacy_state = home / f".{legacy_name}"
    legacy_app = legacy_state / "app"
    legacy_bin = legacy_state / "bin"
    legacy_cache = legacy_state / "model-cache" / "voice.bin"
    legacy_plist = home / "Library" / "LaunchAgents" / f"com.keegoid.{legacy_name}.plist"
    legacy_shim = home / ".local" / "bin" / ("codex" + "-speak")
    legacy_app.mkdir(parents=True)
    legacy_bin.mkdir(parents=True)
    legacy_cache.parent.mkdir(parents=True)
    legacy_cache.write_text("cache\n", encoding="utf-8")
    legacy_plist.parent.mkdir(parents=True, exist_ok=True)
    legacy_plist.write_text("legacy plist\n", encoding="utf-8")
    legacy_shim.write_text(f"#!/usr/bin/env bash\n# {legacy_name}-managed-shim\n", encoding="utf-8")
    legacy_shim.chmod(0o755)

    command = installed_command(tmp_path, "agent-voice")
    uninstall = run_with_home([str(command), "uninstall"], tmp_path, extra_env=env, timeout=20)

    assert uninstall.returncode == 0, uninstall.stderr
    assert not legacy_app.exists()
    assert not legacy_bin.exists()
    assert legacy_cache.read_text(encoding="utf-8") == "cache\n"
    assert not legacy_plist.exists()
    assert not legacy_shim.exists()


def test_uninstall_removes_legacy_cache_with_destroy_caches(tmp_path: Path) -> None:
    installer = require_installer()
    home = tmp_path / "home"
    fake_bin = tmp_path / "fake-bin"
    make_fake_bin(fake_bin, "launchctl", "#!/bin/sh\nexit 0\n")
    env = {"PATH": f"{fake_bin}:{home / '.local' / 'bin'}:{getattr(os, 'environ').get('PATH', '')}"}

    install = run_with_home([str(installer)], tmp_path, input_text="n\n", extra_env=env, timeout=20)
    assert install.returncode == 0, install.stderr

    legacy_name = "codex" + "-tts"
    legacy_state = home / f".{legacy_name}"
    legacy_cache = legacy_state / "model-cache" / "voice.bin"
    legacy_note = legacy_state / "notes.txt"
    legacy_cache.parent.mkdir(parents=True)
    legacy_cache.write_text("cache\n", encoding="utf-8")
    legacy_note.write_text("keep me\n", encoding="utf-8")

    command = installed_command(tmp_path, "agent-voice")
    uninstall = run_with_home([str(command), "uninstall", "--destroy-caches"], tmp_path, extra_env=env, timeout=20)

    assert uninstall.returncode == 0, uninstall.stderr
    assert not legacy_cache.exists()
    assert legacy_note.read_text(encoding="utf-8") == "keep me\n"


def test_installer_fails_when_launchd_bootstrap_fails(tmp_path: Path) -> None:
    installer = require_installer()
    home = tmp_path / "home"
    fake_bin = tmp_path / "fake-bin"
    make_fake_bin(
        fake_bin,
        "uname",
        """
        #!/bin/sh
        case "$1" in
          -s) echo Darwin ;;
          -m) echo arm64 ;;
        esac
        """,
    )
    make_fake_bin(
        fake_bin,
        "uv",
        """
        #!/bin/sh
        project=""
        while [ "$#" -gt 0 ]; do
          if [ "$1" = "--project" ]; then
            project="$2"
            shift 2
          else
            shift
          fi
        done
        mkdir -p "$project/.venv/bin"
        printf '#!/bin/sh\n' > "$project/.venv/bin/python"
        chmod +x "$project/.venv/bin/python"
        """,
    )
    make_fake_bin(
        fake_bin,
        "launchctl",
        """
        #!/bin/sh
        case "$1" in
          bootout) exit 0 ;;
          bootstrap) echo "bootstrap denied" >&2; exit 42 ;;
          print) exit 42 ;;
          kickstart) exit 42 ;;
        esac
        exit 0
        """,
    )

    result = run_with_home(
        [str(installer)],
        tmp_path,
        input_text="n\n",
        extra_env={
            "AGENT_VOICE_TEST_MODE": "0",
            "PATH": f"{fake_bin}:{home / '.local' / 'bin'}:{getattr(os, 'environ').get('PATH', '')}",
        },
        timeout=20,
    )

    assert result.returncode != 0
    assert "bootstrap denied" in result.stderr


def test_agent_voice_restart_bootstraps_after_unload_without_force_kickstart(tmp_path: Path) -> None:
    installer = require_installer()
    home = tmp_path / "home"
    fake_bin = tmp_path / "fake-bin"
    state = tmp_path / "launchd.state"
    log = tmp_path / "launchctl.log"
    make_fake_bin(
        fake_bin,
        "launchctl",
        f"""
        #!/usr/bin/env bash
        printf '%s\\n' "$*" >> "{log}"
        case "$1" in
          print)
            if [[ -f "{state}" ]]; then
              exit 0
            fi
            exit 42
            ;;
          bootout)
            rm -f "{state}"
            exit 0
            ;;
          bootstrap)
            touch "{state}"
            exit 0
            ;;
          kickstart)
            exit 0
            ;;
        esac
        exit 0
        """,
    )
    env = {"PATH": f"{fake_bin}:{home / '.local' / 'bin'}:{getattr(os, 'environ').get('PATH', '')}"}

    install = run_with_home([str(installer)], tmp_path, input_text="n\n", extra_env=env, timeout=20)
    assert install.returncode == 0, install.stderr
    state.touch()

    command = installed_command(tmp_path, "agent-voice")
    restart = run_with_home([str(command), "restart"], tmp_path, extra_env=env, timeout=20)

    assert restart.returncode == 0, restart.stderr
    assert state.exists()
    assert "kickstart -k" not in log.read_text(encoding="utf-8")


def test_agent_voice_restart_force_kickstarts_when_unload_leaves_job_loaded(tmp_path: Path) -> None:
    installer = require_installer()
    home = tmp_path / "home"
    fake_bin = tmp_path / "fake-bin"
    state = tmp_path / "launchd.state"
    log = tmp_path / "launchctl.log"
    make_fake_bin(
        fake_bin,
        "launchctl",
        f"""
        #!/usr/bin/env bash
        printf '%s\\n' "$*" >> "{log}"
        case "$1" in
          print)
            if [[ -f "{state}" ]]; then
              exit 0
            fi
            exit 42
            ;;
          bootout)
            exit 0
            ;;
          bootstrap)
            touch "{state}"
            exit 0
            ;;
          kickstart)
            if [[ "$2" = "-k" ]]; then
              touch "{state}"
              exit 0
            fi
            exit 42
            ;;
        esac
        exit 0
        """,
    )
    env = {"PATH": f"{fake_bin}:{home / '.local' / 'bin'}:{getattr(os, 'environ').get('PATH', '')}"}

    install = run_with_home([str(installer)], tmp_path, input_text="n\n", extra_env=env, timeout=20)
    assert install.returncode == 0, install.stderr
    state.touch()

    command = installed_command(tmp_path, "agent-voice")
    restart = run_with_home([str(command), "restart"], tmp_path, extra_env=env, timeout=20)

    assert restart.returncode == 0, restart.stderr
    assert state.exists()
    assert "kickstart -k gui/" in log.read_text(encoding="utf-8")


def _state(tmp_path: Path) -> Path:
    return tmp_path / "home" / ".agent-voice"


def test_installer_records_default_voice_and_keeps_it_on_rerun(tmp_path: Path) -> None:
    installer = require_installer()

    first = run_with_home([str(installer), "--no-codex-config", "--default-voice", "fig_warm_deadpan"], tmp_path, timeout=20)
    again = run_with_home([str(installer), "--no-codex-config"], tmp_path, timeout=20)

    assert first.returncode == 0, first.stderr
    assert again.returncode == 0, again.stderr
    assert (_state(tmp_path) / "default-voice").read_text(encoding="utf-8").strip() == "fig_warm_deadpan"


def test_installer_rejects_a_malformed_default_voice(tmp_path: Path) -> None:
    result = run_with_home([str(require_installer()), "--no-codex-config", "--default-voice", "bad voice"], tmp_path, timeout=20)

    assert result.returncode == 2
    assert not (_state(tmp_path) / "default-voice").exists()


def test_installer_keeps_no_service_until_service_is_passed(tmp_path: Path) -> None:
    installer = require_installer()
    plist = tmp_path / "home" / "Library" / "LaunchAgents" / "com.keegoid.agent-voice.plist"

    run_with_home([str(installer), "--no-codex-config", "--no-service"], tmp_path, timeout=20)
    rerun = run_with_home([str(installer), "--no-codex-config"], tmp_path, timeout=20)

    assert rerun.returncode == 0, rerun.stderr
    assert (_state(tmp_path) / "no-service").exists()
    assert not plist.exists()

    enabled = run_with_home([str(installer), "--no-codex-config", "--service"], tmp_path, timeout=20)

    assert enabled.returncode == 0, enabled.stderr
    assert not (_state(tmp_path) / "no-service").exists()
    assert plist.exists()


def test_installer_migrates_choices_from_a_setup_manifest(tmp_path: Path) -> None:
    state = _state(tmp_path)
    state.mkdir(parents=True)
    (state / "install-manifest.json").write_text(
        json.dumps({"installer": "agent-voice-setup", "default_voice": "fig_warm_deadpan", "service_mode": "session"}),
        encoding="utf-8",
    )

    result = run_with_home([str(require_installer()), "--no-codex-config"], tmp_path, timeout=20)

    assert result.returncode == 0, result.stderr
    assert (state / "default-voice").read_text(encoding="utf-8").strip() == "fig_warm_deadpan"
    assert (state / "no-service").exists()


def test_installer_omits_hermes_until_with_hermes_and_migrates_setup_installs(tmp_path: Path) -> None:
    installer = require_installer()
    app = _state(tmp_path) / "app" / "agent_voice"

    run_with_home([str(installer), "--no-codex-config", "--without-hermes"], tmp_path, timeout=20)
    rerun = run_with_home([str(installer), "--no-codex-config"], tmp_path, timeout=20)
    assert rerun.returncode == 0, rerun.stderr
    assert not (app / "hermes_config.py").exists()
    assert (app / "server.py").exists()

    restored = run_with_home([str(installer), "--no-codex-config", "--with-hermes"], tmp_path, timeout=20)
    assert restored.returncode == 0, restored.stderr
    assert (app / "hermes_config.py").exists()
    assert not (_state(tmp_path) / "without-hermes").exists()


def test_installer_treats_a_setup_manifest_as_without_hermes(tmp_path: Path) -> None:
    state = _state(tmp_path)
    state.mkdir(parents=True)
    (state / "install-manifest.json").write_text(json.dumps({"installer": "agent-voice-setup"}), encoding="utf-8")

    result = run_with_home([str(require_installer()), "--no-codex-config"], tmp_path, timeout=20)

    assert result.returncode == 0, result.stderr
    assert not (state / "app" / "agent_voice" / "hermes_config.py").exists()
    assert (state / "without-hermes").exists()


def test_installer_refuses_an_unreadable_manifest(tmp_path: Path) -> None:
    state = _state(tmp_path)
    state.mkdir(parents=True)
    (state / "install-manifest.json").write_text('{"service_mode": "session"', encoding="utf-8")

    result = run_with_home([str(require_installer()), "--no-codex-config"], tmp_path, timeout=20)

    assert result.returncode == 1
    assert "Cannot read" in result.stderr
    assert not (state / "app").exists()
