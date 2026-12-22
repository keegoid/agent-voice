# agent-voice Agent Instructions

These instructions apply to human and automated contributions. Keep changes
scoped and preserve unrelated local work.

## Branches, PRs, and Reviews

Use a topic branch and standard Git/GitHub commands, or your own workflow
tools. Commit with your configured identity and open a pull request describing
the change and its validation. Fork the repository first if you do not have
push access.

Review the diff and run relevant checks before committing. Do not commit
credentials, generated audio, or machine-specific configuration.

## Checks

The full Python suite needs macOS Apple Silicon and the MLX extra:

```bash
uv run --python 3.13 --extra mlx pytest -q
```

For setup changes, also run `bash setup/tests/test_setup.sh`. See the
[development instructions](README.md#development) for environment setup.

## Installed Runtime Sync

Only update an installed runtime when requested; the installer can restart its
launchd service. After merging and updating local `main`, use the repo script
instead of manually copying into `~/.agent-voice`:

```bash
scripts/sync-installed --from main --test
```

The sync script runs the installer from the checked-out source, skips
interactive Codex config edits, writes `~/.agent-voice/install-manifest.json`,
and verifies `/v1/health` unless `--no-verify` is explicitly passed.
The installer keeps the installed default voice (`~/.agent-voice/default-voice`)
and service choice (`~/.agent-voice/no-service`), so a sync after
`setup/setup.sh` changes neither.

## Adapter Sync

`AGENT_GUIDE.md` is canonical. `CLAUDE.md` and `AGENTS.md` are identical copies
for tools that discover those filenames. After editing `AGENT_GUIDE.md`,
regenerate them from the repository root:

```bash
cp AGENT_GUIDE.md AGENTS.md
cp AGENT_GUIDE.md CLAUDE.md
```

Do not edit `CLAUDE.md` or `AGENTS.md` directly.
